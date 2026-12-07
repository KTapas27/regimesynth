"""HTTP front for rs.scenarios — standard library only.

    python3 scenario_api.py --port 8800

    GET /            the browser UI (web/index.html)
    GET /health
    GET /scenarios?dataset=bnf_2023&regime=stressed&n=100&iv0=0.18&spot=50000&dte=0
    GET /stress?dataset=bnf_2023&regime=stressed&n=50&iv0=0.18&spot=50000&dte=0&spec=bn_expiry_day_strangle

Generated returns are drift-calibrated by default (rs.calibration); pass
calibrated=0 for the raw generator. Every response says which it got, and
carries a `drift_check`: the calibration fixes the average drift over training
conditions, not a given request's, so a response whose sessions trend says so.

/scenarios returns index-level risk plus a few downsampled example paths;
/stress runs the strategy and returns its P&L distribution. n is capped (500
for scenarios, 200 for stress) because every stress session runs the full
executor.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

import rs  # noqa: F401
from rs import scenarios

STRESS_CAP = 200
WEB_DIR = Path(__file__).resolve().parent / "web"
STATIC = {"/": ("index.html", "text/html; charset=utf-8")}


def _query(q: dict) -> dict:
    get = lambda k, d: q.get(k, [d])[0]  # noqa: E731
    return {"dataset": get("dataset", "bnf_2023"), "regime": get("regime", "normal"),
            "n": int(get("n", 100)), "iv0": float(get("iv0", 0.15)),
            "spot0": float(get("spot", 50000)), "dte": int(get("dte", 0)),
            "seed": int(get("seed", 7)), "spec": get("spec", "bn_expiry_day_strangle"),
            "calibrated": get("calibrated", "1") not in ("0", "false", "no")}


def handle(path: str, query: dict) -> tuple:
    """(status, body) for a request. Pure: the server only does I/O around it."""
    try:
        if path == "/health":
            return 200, {"ok": True, "datasets": sorted(scenarios.MODELS),
                         "regimes": sorted(scenarios.REGIMES)}
        p = _query(query)
        if p["dataset"] not in scenarios.MODELS:
            return 400, {"error": f"dataset must be one of {sorted(scenarios.MODELS)}"}
        if path == "/scenarios":
            gen = scenarios.sessions(p["dataset"], p["regime"], p["n"], p["iv0"], p["spot0"],
                                     p["dte"], seed=p["seed"], calibrated=p["calibrated"])
            step = max(1, len(gen["timestamps"]) // 60)
            examples = [np.round(gen["spot"][i, ::step], 2).tolist() for i in range(min(5, p["n"]))]
            risk = scenarios.index_risk(gen)
            return 200, {"request": p, "drift_calibrated": gen["drift_calibrated"],
                         "drift_check": scenarios.drift_check(risk), "index_risk": risk,
                         "example_spot_paths": examples, "minutes_per_point": step}
        if path == "/stress":
            if p["n"] > STRESS_CAP:
                return 400, {"error": f"n is capped at {STRESS_CAP} for /stress"}
            gen = scenarios.sessions(p["dataset"], p["regime"], p["n"], p["iv0"], p["spot0"],
                                     p["dte"], seed=p["seed"], calibrated=p["calibrated"])
            risk = scenarios.strategy_risk(gen, p["spec"])
            index = scenarios.index_risk(gen)
            return 200, {"request": p, "drift_calibrated": gen["drift_calibrated"],
                         "drift_check": scenarios.drift_check(index),
                         "strategy_risk": risk, "index_risk": index}
        return 404, {"error": "unknown path", "paths": ["/health", "/scenarios", "/stress"]}
    except (ValueError, KeyError, FileNotFoundError) as e:
        return 400, {"error": str(e)}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        url = urlparse(self.path)
        if url.path in STATIC:
            return self._static(*STATIC[url.path])
        status, body = handle(url.path, parse_qs(url.query))
        self._send(status, json.dumps(body, default=float).encode(), "application/json")

    def _static(self, name: str, ctype: str) -> None:
        """Serve one named file from web/. The map is closed, so no path can be
        constructed from the request; a missing file is reported, not guessed at."""
        path = WEB_DIR / name
        if not path.is_file():
            return self._send(404, json.dumps({"error": f"web/{name} is missing"}).encode(),
                              "application/json")
        self._send(200, path.read_bytes(), ctype)

    def _send(self, status: int, data: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):  # noqa: N802
        pass  # one line per request is noise during a demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 to accept connections from outside this machine "
                         "(the service has no authentication — only do this behind one)")
    args = ap.parse_args()
    ap_host = args.host
    print(f"RegimeSynth scenario service — open http://{ap_host}:{args.port}/")
    print(f"  API: /health  /scenarios  /stress")
    ThreadingHTTPServer((ap_host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
