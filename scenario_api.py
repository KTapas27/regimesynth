"""HTTP front for rs.scenarios — standard library only.

    python3 scenario_api.py --port 8800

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
from urllib.parse import parse_qs, urlparse

import numpy as np

import rs  # noqa: F401
from rs import scenarios

STRESS_CAP = 200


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
        status, body = handle(url.path, parse_qs(url.query))
        data = json.dumps(body, default=float).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8800)
    args = ap.parse_args()
    print(f"scenario API on http://127.0.0.1:{args.port}  (/health, /scenarios, /stress)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
