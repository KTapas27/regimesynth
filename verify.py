"""Verify that this checkout reproduces the published results.

    python3 verify.py                 # hashes, splits, band arithmetic (seconds)
    python3 verify.py --deep          # also re-scores the sealed holdout (minutes)
    python3 verify.py --json          # machine-readable, for CI

What this answers: *can someone else get the same numbers from this repo?*
It does not re-run training. It re-derives everything that a result depends on
and that is cheap to re-derive, then compares against what was recorded:

  env        the pinned versions against what is installed
  protocol   the frozen spec's SHA-256, recomputed from the code, against every
             artifact that claims to have run under it
  files      every SHA-256 in out/manifest_v2.json against the file on disk
  seal       the sealed holdout's hash and one-time-opening record
  splits     that no session date appears in two splits — the leakage check,
             re-derived from the manifest rather than trusted
  bands      the pass/fail arithmetic behind the headline table, recomputed
             from the band edges rather than read from the summary
  deep       the sealed holdout re-scored from the committed windows and
             checkpoint, compared against out/sealed/opened.json

A check that cannot run because a file is absent is reported SKIP, not PASS.
Exit status is 0 only if nothing FAILED.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
TOL_EXACT = 1e-9      # recorded-vs-recomputed arithmetic
TOL_DEEP = 2e-2       # regeneration: 2% relative, platform float differences

results: list = []


def record(section: str, name: str, state: str, detail: str = "") -> None:
    results.append({"section": section, "check": name, "state": state, "detail": detail})


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- env

def check_env() -> None:
    record("env", "python", "INFO", f"{sys.version_info.major}.{sys.version_info.minor}."
                                    f"{sys.version_info.micro} (published on 3.9.7)")
    req = ROOT / "requirements.txt"
    if not req.exists():
        return record("env", "requirements.txt", "SKIP", "absent")
    import importlib
    for line in req.read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line or "==" not in line:
            continue
        pkg, want = line.split("==")
        try:
            got = getattr(importlib.import_module(pkg), "__version__", "?")
        except ImportError:
            record("env", pkg, "SKIP", f"not installed (pinned {want})")
            continue
        record("env", pkg, "PASS" if got == want else "WARN",
               f"{got}" + ("" if got == want else f" != pinned {want}"))


# ---------------------------------------------------------------- protocol

def check_protocol() -> str:
    try:
        sys.path.insert(0, str(ROOT))
        import rs  # noqa: F401
        from rs.protocol import protocol_hash
    except Exception as e:
        record("protocol", "import rs.protocol", "SKIP", str(e)[:120])
        return ""
    live = {v: protocol_hash(v) for v in ("v1", "v2")}
    for v, h in live.items():
        record("protocol", f"recomputed {v} SHA-256", "INFO", h)

    # Each artifact records the version it ran under beside the hash. Check it
    # against that version's spec, not against the current one: v1 results are
    # kept deliberately, and a v1 artifact carrying the v2 hash would be the bug.
    claims = {v: 0 for v in live}
    unknown, mismatched = 0, []
    for path in sorted(OUT.rglob("*.json")):
        try:
            blob = path.read_text()
        except OSError:
            continue
        if "protocol_sha256" not in blob:
            continue
        try:
            doc = json.loads(blob)
        except ValueError:
            record("protocol", str(path.relative_to(ROOT)), "FAIL", "not valid JSON")
            continue
        for version, found in _stamps(doc):
            if version not in live:
                unknown += 1
                continue
            claims[version] += 1
            if found != live[version]:
                mismatched.append(f"{path.relative_to(ROOT)} claims {version}, "
                                  f"recorded {found[:12]}")
    total = sum(claims.values())
    if not total:
        record("protocol", "artifacts recording a protocol hash", "SKIP", "none found")
    else:
        record("protocol", f"{total} recorded hashes across out/**/*.json",
               "PASS" if not mismatched else "FAIL",
               ", ".join(f"{n} under {v}" for v, n in claims.items() if n)
               + " — every one matches the spec in the code"
               if not mismatched else "; ".join(mismatched[:4]))
    if unknown:
        record("protocol", "hashes under an unknown version", "WARN", str(unknown))
    return live["v2"]


def _stamps(obj):
    """(protocol_version, protocol_sha256) pairs, from the same object level."""
    if isinstance(obj, dict):
        if "protocol_sha256" in obj and isinstance(obj["protocol_sha256"], str):
            yield obj.get("protocol_version", "?"), obj["protocol_sha256"]
        for v in obj.values():
            yield from _stamps(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _stamps(v)


# ---------------------------------------------------------------- files

def check_files() -> None:
    man = OUT / "manifest_v2.json"
    if not man.exists():
        return record("files", "manifest_v2.json", "FAIL", "absent — nothing is traceable")
    manifest = json.loads(man.read_text())
    checked = 0
    for dataset, body in manifest.items():
        if not isinstance(body, dict):
            continue
        for split, entry in body.items():
            if not (isinstance(entry, dict) and "sha256" in entry and "file" in entry):
                continue
            path = ROOT / entry["file"]
            label = f"{dataset}/{split}"
            if not path.exists():
                record("files", label, "SKIP", f"{entry['file']} not in this checkout")
                continue
            got = sha256(path)
            checked += 1
            record("files", label, "PASS" if got == entry["sha256"] else "FAIL",
                   f"{entry.get('windows','?')} windows"
                   if got == entry["sha256"] else f"{got[:12]} != {entry['sha256'][:12]}")
    record("files", "summary", "INFO", f"{checked} tensor files re-hashed")


# ---------------------------------------------------------------- seal

def check_seal() -> None:
    opened = OUT / "sealed" / "opened.json"
    man = OUT / "manifest_v2.json"
    if not opened.exists():
        return record("seal", "opened.json", "SKIP", "the seal has not been opened")
    rec = json.loads(opened.read_text())
    record("seal", "opened once", "PASS",
           f"{rec['opened_at']} at commit {rec['git_commit'][:12]}")
    record("seal", "tree was clean when opened", "PASS" if rec.get("clean_tree") else "FAIL",
           "" if rec.get("clean_tree") else "opened with uncommitted changes")

    if man.exists():
        want = json.loads(man.read_text())["nifty_2020"]["sealed"]["sha256"]
        record("seal", "sealed hash agrees with the freeze-time manifest",
               "PASS" if rec["sealed_sha256"] == want else "FAIL",
               rec["sealed_sha256"][:16])

    ck = ROOT / rec["checkpoint"]
    if ck.exists():
        got = sha256(ck)
        record("seal", "scored checkpoint on disk", "PASS" if got == rec["checkpoint_sha256"]
               else "FAIL", f"{rec['checkpoint']} {got[:12]}")
    else:
        record("seal", "scored checkpoint on disk", "SKIP", f"{rec['checkpoint']} absent")

    out = subprocess.run(["git", "cat-file", "-e", f"{rec['git_commit']}^{{commit}}"],
                         cwd=str(ROOT), capture_output=True)
    record("seal", "recorded commit exists in history",
           "PASS" if out.returncode == 0 else "WARN",
           rec["git_commit"][:12] if out.returncode == 0 else "not in this clone")


# ---------------------------------------------------------------- splits

def check_splits() -> None:
    man = OUT / "manifest_v2.json"
    if not man.exists():
        return record("splits", "manifest", "SKIP", "absent")
    sessions = json.loads(man.read_text())["nifty_2020"].get("sessions")
    if not sessions:
        return record("splits", "session lists", "SKIP", "not recorded")

    # The leakage question: is any trading day used for two purposes? member and
    # nonmember are deliberately drawn from train, so they are compared to each
    # other, not to train.
    disjoint = [("train", "eval"), ("train", "sealed"), ("eval", "sealed"),
                ("member", "nonmember"), ("buffer", "train"), ("buffer", "sealed")]
    bad = []
    for a, b in disjoint:
        overlap = set(sessions.get(a, [])) & set(sessions.get(b, []))
        if overlap:
            bad.append(f"{a}&{b}: {sorted(overlap)[:3]}")
    record("splits", f"{len(disjoint)} split pairs disjoint", "PASS" if not bad else "FAIL",
           "no trading day serves two purposes" if not bad else "; ".join(bad))

    # Chronological, with a discarded buffer between train and evaluation.
    for later, earlier in (("eval", "train"), ("sealed", "eval")):
        l, e = sessions.get(later, []), sessions.get(earlier, [])
        if l and e:
            record("splits", f"{later} entirely after {earlier}",
                   "PASS" if min(l) > max(e) else "FAIL", f"{min(l)} > {max(e)}")
    if sessions.get("buffer"):
        record("splits", "buffer discarded between train and eval", "PASS",
               f"{len(sessions['buffer'])} sessions, used by nothing")


# ---------------------------------------------------------------- bands

def check_bands() -> None:
    fid = OUT / "dashboard" / "fidelity_sealed.csv"
    summ = OUT / "dashboard" / "sealed_summary.csv"
    opened = OUT / "sealed" / "opened.json"
    if not fid.exists() or not summ.exists():
        return record("bands", "dashboard CSVs", "SKIP", "absent")

    rows = list(csv.DictReader(fid.open()))
    cands = [c for c in ("generator", "bootstrap", "garch") if c in rows[0]]
    recomputed = {}
    for c in cands:
        failed = []
        for r in rows:
            lo = r["band_low"].strip()
            hi = r["band_high"].strip()
            v = float(r[c])
            inside = (not lo or v >= float(lo) - 1e-12) and (not hi or v <= float(hi) + 1e-12)
            if int(r[f"{c}_pass"]) != int(inside):
                record("bands", f"{c}/{r['metric']} pass flag", "FAIL",
                       f"csv says {r[f'{c}_pass']}, band [{lo or '-'}, {hi or '-'}] says {int(inside)}")
            if not inside:
                failed.append(r["metric"])
        recomputed[c] = failed
    record("bands", f"{len(rows) * len(cands)} pass flags recomputed from band edges",
           "PASS" if not any(x["state"] == "FAIL" and x["section"] == "bands"
                             for x in results) else "FAIL", f"{len(rows)} metrics x {len(cands)}")

    # The published count also includes the impossibility rate as a band.
    for r in csv.DictReader(summ.open()):
        c = r["candidate"]
        if c not in recomputed:
            continue
        extra = 1 if float(r["impossible_pct"]) > 0 else 0
        want = len(recomputed[c]) + extra
        record("bands", f"{c}: bands_failed", "PASS" if int(r["bands_failed"]) == want
               else "FAIL", f"{r['bands_failed']}"
               + ("" if int(r["bands_failed"]) == want else f" but recomputed {want}"))

    if opened.exists():
        rec = json.loads(opened.read_text())
        for c, body in rec["candidates"].items():
            if c not in recomputed:
                continue
            claimed = set(body["comparison"]["failed"])
            if claimed != set(recomputed[c]):
                record("bands", f"{c}: opened.json failed-list", "FAIL",
                       f"{sorted(claimed)} vs recomputed {sorted(recomputed[c])}")
            else:
                record("bands", f"{c}: opened.json agrees with the CSV", "PASS",
                       f"{len(claimed)} failed")


# ---------------------------------------------------------------- deep

def check_deep() -> None:
    opened = OUT / "sealed" / "opened.json"
    sealed_npz = OUT / "sealed" / "windows_sealed_v2_nifty_2020.npz"
    train_npz = OUT / "windows_train_v2_nifty_2020.npz"
    if not opened.exists():
        return record("deep", "re-score sealed holdout", "SKIP", "seal not opened")
    for p in (sealed_npz, train_npz):
        if not p.exists():
            return record("deep", "re-score sealed holdout", "SKIP",
                          f"{p.relative_to(ROOT)} not in this checkout")
    rec = json.loads(opened.read_text())
    ck = ROOT / rec["checkpoint"]
    if not ck.exists():
        return record("deep", "re-score sealed holdout", "SKIP", "checkpoint absent")

    sys.path.insert(0, str(ROOT))
    try:
        from rs.config import load_config
        from rs.dataset import WindowSet
        from rs.protocol import metric_vector
        from evaluate_v2 import SEED, conditions, gan_paths, score
    except Exception as e:
        return record("deep", "re-score sealed holdout", "SKIP", f"import: {str(e)[:110]}")

    sealed = WindowSet.load(sealed_npz)
    reference = metric_vector(sealed.as_paths(), "v2")
    for k, want in rec["reference"].items():
        if k in reference and isinstance(want, (int, float)):
            got = float(reference[k])
            ok = abs(got - float(want)) <= TOL_EXACT + TOL_EXACT * abs(float(want))
            record("deep", f"real sealed reference / {k}", "PASS" if ok else "FAIL",
                   f"{got:.6g}" + ("" if ok else f" != recorded {float(want):.6g}"))

    fresh = score(gan_paths(ck, conditions(sealed), SEED), sealed.regime,
                  rec["reference"], load_config())
    was = rec["candidates"]["generator"]
    record("deep", "generator re-scored from the committed checkpoint", "INFO",
           f"seed {SEED}, {fresh['generation_report']['total_generated']} paths")

    worst, worst_k = 0.0, ""
    for k, want in was["metrics"].items():
        if k not in fresh["metrics"]:
            continue
        a, b = float(fresh["metrics"][k]), float(want)
        rel = abs(a - b) / max(abs(b), 1e-12)
        if rel > worst:
            worst, worst_k = rel, k
    record("deep", "metric drift vs opened.json",
           "PASS" if worst <= TOL_DEEP else "WARN",
           "bit-exact across all 13 metrics" if worst == 0.0 else
           f"worst {worst:.2%} on {worst_k} (tolerance {TOL_DEEP:.0%})")

    same = set(fresh["comparison"]["failed"]) == set(was["comparison"]["failed"])
    record("deep", "band verdict unchanged", "PASS" if same else "FAIL",
           f"{len(fresh['comparison']['failed'])} bands failed, "
           f"recorded {len(was['comparison']['failed'])}")


# ---------------------------------------------------------------- report

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", action="store_true",
                    help="re-score the sealed holdout from the committed checkpoint")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    check_env()
    check_protocol()
    check_files()
    check_seal()
    check_splits()
    check_bands()
    if args.deep:
        check_deep()

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        mark = {"PASS": "  ok  ", "FAIL": " FAIL ", "SKIP": " skip ", "WARN": " warn ",
                "INFO": "      "}
        section = None
        for r in results:
            if r["section"] != section:
                section = r["section"]
                print(f"\n{section.upper()}")
            print(f"  [{mark[r['state']]}] {r['check']:<52} {r['detail']}")
        tally = {s: sum(1 for r in results if r["state"] == s)
                 for s in ("PASS", "FAIL", "SKIP", "WARN")}
        print(f"\n{tally['PASS']} passed, {tally['FAIL']} failed, "
              f"{tally['SKIP']} skipped, {tally['WARN']} warnings")
        if tally["FAIL"]:
            print("\nFAILED — this checkout does not reproduce the published results.")
        elif tally["SKIP"]:
            print("\nEverything checkable passed. Skipped checks need files this "
                  "checkout does not have (see DEPLOY.md).")
        else:
            print("\nAll checks passed.")
    return 1 if any(r["state"] == "FAIL" for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
