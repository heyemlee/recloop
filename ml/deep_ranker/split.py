"""The time split of a prepared KuaiRand version, and what each part holds.

The parts are ranges of the logs' `date` (inclusive; design §24.2, settled in stage 1 on 1K and
Pure: `date` is the Beijing day, and 1K has 0.33-0.44 M standard rows every day, 04-08 .. 05-08):

  history   04-08 .. 04-21   standard exposures, for sequences and counts only
  train     04-22 .. 05-03   standard exposures: the training rows
  valid     05-04 .. 05-05
  test      05-06 .. 05-08
  random_train, random_valid, random_test: the random intervention's exposures of the same
            days. They are never training rows; random_valid and random_test are the
            evaluation sets without the recommender's exposure bias.

`make kuairand-split KUAIRAND=1K` (SPLIT_FLAGS="--train-from 20220422 --valid-from 20220504
--test-from 20220506") writes split.json next to the prepared logs: the boundaries and, for
each part, its rows, users, videos and label rates, and the share of its rows whose user or
video has no standard exposure before the part starts, or none in train.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ml import paths
from ml.deep_ranker import kuairand as kr

COLUMNS = ("date", "user_id", "video_id", *kr.LABELS)


def _day(yyyymmdd: int) -> date:
    return date(yyyymmdd // 10000, yyyymmdd // 100 % 100, yyyymmdd % 100)


def _yyyymmdd(d: date) -> int:
    return d.year * 10000 + d.month * 100 + d.day


@dataclass(frozen=True)
class Split:
    first: int = 20220408
    train_from: int = 20220422
    valid_from: int = 20220504
    test_from: int = 20220506
    last: int = 20220508

    def __post_init__(self):
        days = (self.first, self.train_from, self.valid_from, self.test_from, self.last)
        for d in days:
            _day(d)  # a real date
        if not self.first < self.train_from < self.valid_from < self.test_from <= self.last:
            raise ValueError(f"the split's days are not in order: {days}")

    def ranges(self) -> dict[str, tuple[int, int]]:
        """Each standard part's first and last day."""

        def before(d: int) -> int:
            return _yyyymmdd(_day(d) - timedelta(days=1))

        return {
            "history": (self.first, before(self.train_from)),
            "train": (self.train_from, before(self.valid_from)),
            "valid": (self.valid_from, before(self.test_from)),
            "test": (self.test_from, self.last),
        }

    def part(self, yyyymmdd: int) -> str | None:
        for name, (lo, hi) in self.ranges().items():
            if lo <= yyyymmdd <= hi:
                return name
        return None


def files(prepared: Path, log: str, lo: int, hi: int) -> list[Path]:
    """The prepared log's date files from lo to hi (yyyymmdd, inclusive)."""
    out = []
    for p in sorted((prepared / "logs" / log).glob("*.parquet")):
        if p.stem.isdigit() and lo <= int(p.stem) <= hi:
            out.append(p)
    return out


def read(prepared: Path, log: str, lo: int, hi: int, columns=COLUMNS) -> pa.Table:
    tables = [pq.read_table(p, columns=list(columns)) for p in files(prepared, log, lo, hi)]
    if not tables:
        return pa.table({c: pa.array([], pa.int64()) for c in columns})
    return pa.concat_tables(tables, promote_options="permissive")


def _share(mask: np.ndarray) -> float | None:
    return round(float(mask.mean()), 4) if len(mask) else None


def describe(t: pa.Table, seen_users, seen_videos, train_users, train_videos) -> dict:
    u, v = t["user_id"].to_numpy(), t["video_id"].to_numpy()
    out = {
        "rows": t.num_rows,
        "days": len(np.unique(t["date"].to_numpy())),
        "users": len(np.unique(u)),
        "videos": len(np.unique(v)),
        "rates": {c: _share(t[c].to_numpy(zero_copy_only=False) == 1) for c in kr.LABELS},
        "new_users": _share(~np.isin(u, seen_users)),
        "new_videos": _share(~np.isin(v, seen_videos)),
    }
    if train_users is not None:
        out["users_not_in_train"] = _share(~np.isin(u, train_users))
        out["videos_not_in_train"] = _share(~np.isin(v, train_videos))
    return out


def run(version: str, split: Split, prepared_root: Path = paths.KUAIRAND_PREPARED) -> dict:
    prepared = prepared_root / kr.VERSIONS[version].directory
    if not (prepared / "prepare.json").exists():
        raise SystemExit(
            f"{prepared} is not prepared: run `make kuairand-prepare KUAIRAND={version}`"
        )
    parts, seen_u, seen_v = {}, np.empty(0, np.int64), np.empty(0, np.int64)
    train_u = train_v = None
    standard = {}
    for name, (lo, hi) in split.ranges().items():
        t = read(prepared, "standard", lo, hi)
        standard[name] = t
        later = name in ("valid", "test")
        parts[name] = {"from": lo, "to": hi} | describe(
            t, seen_u, seen_v, train_u if later else None, train_v if later else None
        )
        if name != "history":
            t_rand = read(prepared, "random", lo, hi)
            parts[f"random_{name}"] = {"from": lo, "to": hi} | describe(
                t_rand, seen_u, seen_v, train_u if later else None, train_v if later else None
            )
        seen_u = np.union1d(seen_u, t["user_id"].to_numpy())
        seen_v = np.union1d(seen_v, t["video_id"].to_numpy())
        if name == "train":
            train_u, train_v = (
                np.unique(t["user_id"].to_numpy()),
                np.unique(t["video_id"].to_numpy()),
            )
    used, outside = {}, {}
    for log in ("standard", "random"):
        stems = sorted(p.stem for p in (prepared / "logs" / log).glob("*.parquet"))
        inside = [s for s in stems if s.isdigit() and split.part(int(s)) is not None]
        used[log] = len(inside)
        outside[log] = [s for s in stems if s not in inside]
    report = {
        "version": version,
        "split": asdict(split),
        "ranges": split.ranges(),
        "parts": parts,
        "date_files_used": used,
        "date_files_outside_the_split": outside,
    }
    (prepared / "split.json").write_text(json.dumps(report, indent=1) + "\n")
    for line in summary(report):
        print(line)
    print(f"report    {prepared / 'split.json'}")
    return report


def summary(report: dict) -> list[str]:
    lines = [f"{'part':13} {'days':>13} {'rows':>12} {'users':>7} {'videos':>10}  click  long  like  new u  new v"]  # fmt: skip
    for name, p in report["parts"].items():
        r = p["rates"]

        def pct(x):
            return "    -" if x is None else f"{x:5.1%}"

        lines.append(
            f"{name:13} {p['from']}-{p['to'] % 10000:04d} {p['rows']:>12,} {p['users']:>7,} "
            f"{p['videos']:>10,}  {pct(r['is_click'])} {pct(r['long_view'])} {pct(r['is_like'])}"
            f"  {pct(p['new_users'])}  {pct(p['new_videos'])}"
        )
    for log, days in report["date_files_outside_the_split"].items():
        if days:
            lines.append(f"outside   {log} days not in any part: {days}")
    return lines


def main(argv: list[str] | None = None) -> None:
    d = Split()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", choices=list(kr.VERSIONS), default="1K")
    p.add_argument("--prepared", type=Path, default=paths.KUAIRAND_PREPARED)
    for name in ("first", "train_from", "valid_from", "test_from", "last"):
        p.add_argument(f"--{name.replace('_', '-')}", type=int, default=getattr(d, name), metavar="YYYYMMDD")  # fmt: skip
    args = p.parse_args(argv)
    split = Split(args.first, args.train_from, args.valid_from, args.test_from, args.last)
    run(args.version, split, args.prepared)


if __name__ == "__main__":
    main()
