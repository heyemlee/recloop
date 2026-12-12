"""A/A, then the A/B of the ranker (design §8, §16 M4, §24.4 M8), simulated traffic.

Two phases in the rank layer over all users, 50 / 50, one after the other. --test lightgbm
(M4, the default) -> artifacts/ab/:

  rank-aa-v1   a: rrf        b: rrf          identical arms: a difference is noise or a bug
  rank-ab-v1   rrf: rrf      lightgbm: lightgbm

--test deep (M8: a bundle with the deep ranker) -> artifacts/ab/deep/:

  rank-aa-v2   a: lightgbm   b: lightgbm
  rank-ab-v2   lightgbm: lightgbm   deep: deep

The A/A runs first, so the analysis is validated on it before the A/B is read (§19, 2026-11-07).
Each phase starts from the same state: the consumers catch up, Redis is reseeded (the dataset
users' training histories, as `make seed`), the experiment is set through the admin api, and the
traffic starts once the api serves the new experiment config. The standing campaigns keep the
sponsored slots running, as in production.

The analysis reads the sample job's attributed impressions: run `make samples` afterwards, then
`make ab-report` (analysis/ab_report.py -> docs/results/ab.md, ab_deep.md).

Writes <out>/run.json: the phases with their times, experiments, config versions and the
simulator's summaries.

Usage: python -m sim.ab [--test lightgbm|deep] [--seconds 1200] [--only aa|ab]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from sim import ads as ads_mod
from sim import redis_stats, standing
from sim import traffic as traffic_mod
from sim.admin import Admin

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "artifacts" / "ab"


def phases(version: int, control: str, treatment: str) -> dict:
    return {
        "aa": {
            "exp_id": f"rank-aa-v{version}",
            "variants": [
                {"name": "a", "share": 50, "params": {"ranker": control}},
                {"name": "b", "share": 50, "params": {"ranker": control}},
            ],
        },
        "ab": {
            "exp_id": f"rank-ab-v{version}",
            "variants": [
                {"name": control, "share": 50, "params": {"ranker": control}},
                {"name": treatment, "share": 50, "params": {"ranker": treatment}},
            ],
        },
    }


TESTS = {"lightgbm": (phases(1, "rrf", "lightgbm"), OUT), "deep": (phases(2, "lightgbm", "deep"), OUT / "deep")}  # fmt: skip
PHASES = TESTS["lightgbm"][0]


def reset_state() -> None:
    """Consumers caught up, then Redis back to the seed state (as the billing runs do)."""
    agg = ROOT / ".cache" / "bin" / "aggregator"
    for group in ("log-sink", "aggregator", "billing"):
        subprocess.run([str(agg), "wait-lag", group], check=True)
    subprocess.run([sys.executable, "-m", "ml.data.seed_redis"], check=True, cwd=ROOT)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--api", default=os.environ.get("RECLOOP_API_URL", "http://127.0.0.1:18080"))
    p.add_argument("--seconds", type=float, default=1200)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument(
        "--think-ms",
        type=traffic_mod.think_arg,
        default=traffic_mod.THINK_MS,
        help="min,max pause between a session's page views",
    )
    p.add_argument("--test", choices=sorted(TESTS), default="lightgbm")
    p.add_argument("--only", choices=sorted(PHASES))
    p.add_argument("--out", type=Path, help="default: artifacts/ab/ (lightgbm), artifacts/ab/deep/")
    args = p.parse_args(argv)
    test_phases, default_out = TESTS[args.test]
    args.out = args.out or default_out
    admin = Admin(args.api, actor="ab-run")
    ads = ads_mod.Ads(args.api, os.environ.get("DATABASE_URL", ""))
    campaigns = standing.ensure(ads)
    active = admin.overview()["active"]
    run = {
        "api": args.api,
        "bundle": active,
        "test": args.test,
        "campaigns": len(campaigns),
        "concurrency": args.concurrency,
        "think_ms": list(args.think_ms),
        "phases": {},
    }
    path = args.out / "run.json"
    if path.exists():
        run["phases"] = json.loads(path.read_text()).get("phases", {})
    for name in [args.only] if args.only else list(test_phases):
        spec = test_phases[name]
        admin.stop_layer("rank", keep=spec["exp_id"])
        reset_state()
        version = admin.put_experiment(
            {
                "exp_id": spec["exp_id"],
                "layer": "rank",
                "status": "running",
                "bucket_from": 0,
                "bucket_to": 1000,
                "variants": spec["variants"],
            }
        )
        admin.wait_config(version)
        redis_before = redis_stats.counters()
        traffic = traffic_mod.Traffic(
            args.out / name, args.api, args.concurrency, think_ms=args.think_ms
        )
        t0 = traffic.start(args.seconds)
        print(
            f"ab       {time.strftime('%H:%M:%S')} {name}: {spec['exp_id']} running, {args.seconds:.0f}s of traffic"
        )
        traffic.thread.join()
        traffic.stop()
        t1 = time.time()
        admin.stop_experiment(spec["exp_id"])
        s = traffic.stats
        redis = redis_stats.delta(redis_before, redis_stats.counters())
        print(f"ab       {name}: {redis_stats.describe(redis)}")
        run["phases"][name] = {
            "exp_id": spec["exp_id"],
            "variants": spec["variants"],
            "config_version": version,
            "from": t0,
            "to": t1,
            "sessions": s.sessions,
            "page_views": dict(s.page_views),
            "get_status": {str(k): v for k, v in s.status.items()},
            "events": dict(s.events),
            "ads": dict(s.ads),
            # The state Redis must neither evict nor refuse a write (the report says so if it did).
            "redis": redis,
        }
        args.out.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(run, indent=2) + "\n")
        print(
            f"ab       {name} done: {s.sessions:,} sessions, {sum(s.page_views.values()):,} page views"
        )
    admin.close()


if __name__ == "__main__":
    main()
