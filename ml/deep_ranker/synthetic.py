"""A small KuaiRand-shaped dataset for tests and local runs.

The directory, file names and columns of a real version (`kuairand.py`), filled with random
values. Labels follow the README where its definition is exact (long_view from the play and
video durations); the rest is made up: a hidden user-video affinity raises play time, clicks
and likes. `date` and `hourmin` are the Beijing-time day and hour of `time_ms`, as in the
README's example row. Nothing here models KuaiRand's statistics; it lets the pipeline run end
to end where the real data is not available.

Usage: python -m ml.deep_ranker.synthetic --out DIR [--version 1K] [--users 50] [--videos 300]
"""

from __future__ import annotations

import argparse
import csv
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ml.deep_ranker import kuairand as kr

BEIJING = timezone(timedelta(hours=8))
FIRST_DAY, SPLIT_DAY, LAST_DAY = date(2022, 4, 8), date(2022, 4, 22), date(2022, 5, 8)
RANDOM_POOL = 30  # the random log's videos: ids 0..29
SEED = 20261211

ACTIVE = ("high_active", "full_active", "middle_active", "UNKNOWN")
# (lower edges, labels) of the README's range columns
FOLLOW = ((0, 1, 11, 51, 101, 151, 251, 501), ("0", "(0,10]", "(10,50]", "(50,100]", "(100,150]", "(150,250]", "(250,500]", "500+"))  # fmt: skip
FANS = ((0, 1, 10, 100, 1000, 5000, 10000), ("0", "[1,10)", "[10,100)", "[100,1k)", "[1k,5k)", "[5k,1w)", "[1w,10w)"))  # fmt: skip
FRIENDS = ((0, 1, 5, 30, 60, 120, 250), ("0", "[1,5)", "[5,30)", "[30,60)", "[60,120)", "[120,250)", "250+"))  # fmt: skip
REGISTERED = ((15, 31, 61, 91, 181, 366, 731), ("15-30", "31-60", "61-90", "91-180", "181-365", "366-730", "730+"))  # fmt: skip
ONEHOT_SIZES = (2, 7, 50, 1471, 15, 34, 3, 118, 454, 7, 5, 5, 2, 2, 2, 2, 2, 2)  # README ranges


def _bucket(x: np.ndarray, spec) -> list[str]:
    edges, labels = spec
    return [labels[i] for i in np.searchsorted(edges, x, side="right") - 1]


def _rows(*cols) -> list[list]:
    return [list(r) for r in zip(*(np.asarray(c).tolist() for c in cols), strict=True)]


def _users(rng, n: int) -> list[list]:
    follow, fans = rng.integers(0, 800, n), rng.integers(0, 20000, n)
    friends, days = rng.integers(0, 300, n), rng.integers(15, 4000, n)
    return _rows(
        np.arange(n), rng.choice(ACTIVE, n), *(rng.integers(0, 2, n) for _ in range(3)),
        follow, _bucket(follow, FOLLOW), fans, _bucket(fans, FANS),
        friends, _bucket(friends, FRIENDS), days, _bucket(days, REGISTERED),
        *(rng.integers(0, k, n) for k in ONEHOT_SIZES),
    )  # fmt: skip


def _videos(rng, n: int, duration_ms: np.ndarray) -> tuple[list[list], list[list]]:
    tags = [",".join(map(str, sorted(set(rng.integers(0, 30, 2).tolist())))) for _ in range(n)]
    upload = [(FIRST_DAY - timedelta(days=d)).isoformat() for d in rng.integers(0, 400, n).tolist()]
    size = rng.integers(0, 3, n)
    basic = _rows(
        np.arange(n), rng.integers(0, max(n // 4, 1), n),
        rng.choice(("NORMAL", "AD"), n, p=(0.95, 0.05)), upload,
        rng.choice(("ShortImport", "Web", "LongImport"), n), np.ones(n, dtype=np.int64),
        duration_ms.astype(np.float64), np.array([540, 720, 1080])[size],
        np.array([960, 1280, 1920])[size], rng.integers(0, 10**9, n), rng.integers(0, 10, n),
        tags,
    )  # fmt: skip
    stats = np.round(rng.lognormal(0.0, 1.0, (n, len(kr.VIDEO_STATISTIC_COLUMNS) - 2)), 3)
    statistic = [[v, c, *s] for v, c, s in zip(range(n), rng.integers(1, 100, n).tolist(), stats.tolist(), strict=True)]  # fmt: skip
    return basic, statistic


def _period(rel: str) -> list[date]:
    first, last = (FIRST_DAY, SPLIT_DAY - timedelta(days=1)) if "4_08_to_4_21" in rel else (SPLIT_DAY, LAST_DAY)  # fmt: skip
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def _logs(rng, days, n_users, n_videos, per_day, affinity, duration_ms, random: bool):
    """Exposures of `days`: per_day per user and day (the random log: one, on ~30% of them)."""
    n_days = len(days)
    if random:
        day, user = np.repeat(np.arange(n_days), n_users), np.tile(np.arange(n_users), n_days)
        keep = rng.random(len(day)) < 0.3
        day, user = day[keep], user[keep]
        video = rng.integers(0, min(RANDOM_POOL, n_videos), len(day))
    else:
        day = np.repeat(np.arange(n_days), n_users * per_day)
        user = np.tile(np.repeat(np.arange(n_users), per_day), n_days)
        pop = 1.0 / np.arange(1, n_videos + 1) ** 0.8
        video = rng.choice(n_videos, len(day), p=pop / pop.sum())
    n = len(day)
    start_ms = np.array(
        [int(datetime(d.year, d.month, d.day, tzinfo=BEIJING).timestamp()) * 1000 for d in days]
    )
    offset_ms = rng.integers(0, 86_400_000, n)
    a, dur = affinity[user, video], duration_ms[video]
    play = (dur * rng.exponential(1.0 / (1.0 + np.exp(-a)), n)).astype(np.int64)
    long_view = play >= np.minimum(dur, 18_000)
    click = rng.random(n) < 1.0 / (1.0 + np.exp(1.0 - a))
    like = rng.random(n) < (0.01 + 0.08 * long_view) * (1.0 + (a > 1))
    rare = (rng.random((n, 5)) < 0.005).astype(np.int64)  # follow comment forward hate profile
    stay = rng.integers(1_000, 60_000, (n, 2))
    time_ms = start_ms[day] + offset_ms
    yyyymmdd = np.array([int(d.strftime("%Y%m%d")) for d in days])[day]
    cols = (
        user, video, yyyymmdd, offset_ms // 3_600_000 * 100, time_ms, click, like,
        rare[:, 0], rare[:, 1], rare[:, 2], rare[:, 3], long_view, play, dur,
        rare[:, 4] * stay[:, 0], rare[:, 1] * stay[:, 1], rare[:, 4], np.full(n, int(random)),
        rng.integers(0, 15, n),
    )  # fmt: skip
    order = np.lexsort((time_ms, user))
    return _rows(*(np.asarray(c).astype(np.int64)[order] for c in cols))


def _write_parts(root: Path, rels, columns, rows, headerless_parts: bool) -> None:
    """Rows split into len(rels) contiguous parts; the first part always has the header."""
    for i, (rel, chunk) in enumerate(zip(rels, np.array_split(np.arange(len(rows)), len(rels)), strict=True)):  # fmt: skip
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            if i == 0 or not headerless_parts:
                w.writerow(columns)
            w.writerows(rows[j] for j in chunk.tolist())


def write(
    out: Path,
    version: str = "1K",
    users: int = 50,
    videos: int = 300,
    per_day: int = 3,
    seed: int = SEED,
    headerless_parts: bool = False,
) -> Path:
    """Write <out>/KuaiRand-<version>/ and return it; the same arguments give the same bytes.

    `headerless_parts` writes the second and later parts of a split file without a header.
    """
    spec = kr.VERSIONS[version]
    rng = np.random.default_rng(seed)
    root = out / spec.directory
    duration_ms = rng.integers(3_000, 120_000, videos)
    affinity = rng.normal(0.0, 1.0, (users, videos))
    files = spec.files

    def put(rels, columns, rows):
        _write_parts(root, rels, columns, rows, headerless_parts)

    put(files["user_features"], kr.USER_COLUMNS, _users(rng, users))
    basic, statistic = _videos(rng, videos, duration_ms)
    put(files["video_basic"], kr.VIDEO_BASIC_COLUMNS, basic)
    put(files["video_statistic"], kr.VIDEO_STATISTIC_COLUMNS, statistic)
    for kind in ("standard_log", "random_log"):
        groups: dict[str, list[str]] = {}
        for rel in files[kind]:
            groups.setdefault(re.sub(r"_part\d+", "", rel), []).append(rel)
        for stem, rels in groups.items():
            rows = _logs(
                rng, _period(stem), users, videos, per_day, affinity, duration_ms,
                random=kind == "random_log",
            )  # fmt: skip
            put(rels, kr.LOG_COLUMNS, rows)
    return root


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--version", choices=list(kr.VERSIONS), default="1K")
    parser.add_argument("--users", type=int, default=50)
    parser.add_argument("--videos", type=int, default=300)
    parser.add_argument("--per-day", type=int, default=3)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)
    root = write(args.out, args.version, args.users, args.videos, args.per_day, args.seed)
    print(f"wrote     {root}")


if __name__ == "__main__":
    main()
