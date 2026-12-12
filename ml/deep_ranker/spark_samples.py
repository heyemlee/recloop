"""KuaiRand's samples through Spark (design §24.3): stage 2's feature frames (`features.frame` of
each set the deep ranker reads, with `features.tables` and the counts of `features.history`) for
a version whose logs do not fit in memory (27K: 186 M rows from 04-22 to 05-08).

`make kuairand-samples KUAIRAND=27K` runs it in the sample job's container after `make
kuairand-spark` (the same resources: SPARK_CPUS, SPARK_MEMORY, SPARK_PARTITIONS, SPARK_TMP) and
writes data/processed/kuairand/KuaiRand-<version>/samples/:

  <set>/<yyyymmdd>.parquet        features.frame's columns and types, one file per date of the
                                  set's part, rows in the prepared files' order (stage 2's order)
  users.parquet, videos.parquet   features.tables by id: codes, numbers, upload day, aspect
  samples.json                    the split, the history's prior, rows per set, Spark's resources

A count (a user's or video's standard exposures and positives on the days before an exposure's
day) is a running sum over one row per (key, day): the key's days in the standard log, plus the
days of its random exposures with zeros, each row summing the rows before it. The frames are
made a date file at a time, so each join shuffles one day of rows. `make
test-kuairand-spark` compares the frames with features.py's on synthetic data: integers exactly,
floats within one float32 step (Java's log and log1p may round the last bit unlike numpy's).

Usage (in the container): python -m ml.deep_ranker.spark_samples --version 27K [--cpus 8]
[--memory-gb 5] [--partitions 512] [--tmp /spark-tmp]
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ml import paths
from ml.deep_ranker import features as ft
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import spark_job as sj
from ml.deep_ranker import split as sp

# train.SETS (the ml environment's tests check they agree; train imports torch)
SETS = {
    "train": ("standard", "train"),
    "valid": ("standard", "valid"),
    "test": ("standard", "test"),
    "random_valid": ("random", "valid"),
    "random_test": ("random", "test"),
}
COUNTS = ("n", *kr.LABELS)
COLUMNS = (
    "user_id", "video_id", "date", *kr.LABELS, "tab", "hour", "duration",
    *ft.USER_CATEGORIES, *ft.USER_NUMBERS, *ft.VIDEO_CATEGORIES, "age_days", "aspect",
    *(c for who in ft.WHO for c in (f"{who}_n", f"{who}_n_log", *(f"{who}_{x}{s}" for x in kr.LABELS for s in ("", "_logit")))),
)  # fmt: skip


def _day(c: str = "`date`") -> str:
    """features.days: days since 1970-01-01 of a yyyymmdd integer."""
    parts = (sj._fdiv(c, 10000), f"pmod({sj._fdiv(c, 100)}, 100)", f"pmod({c}, 100)")
    return f"unix_date(make_date({', '.join(f'cast({p} as int)' for p in parts)}))"


def read(spark, files: list[Path], columns: tuple[str, ...]):
    """split.read in Spark: date files, each row with its place in its file (block, row id) and
    its day."""
    from pyspark.sql import functions as F

    return spark.read.parquet(*(str(p) for p in files)).select(
        *columns,
        F.input_file_block_start().alias("_b"),
        F.monotonically_increasing_id().alias("_r"),
        F.expr(_day()).alias("day"),
    )


def _coded(df, columns: tuple[str, ...]):
    """features._codes of each column: the value's position among the column's distinct values,
    sorted; -1 = missing."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    src = df  # values from the table itself: from the joined frame, each join doubles the plan
    for c in columns:
        values = src.select(c).where(F.col(c).isNotNull()).distinct()
        values = values.withColumn("_code", (F.row_number().over(Window.orderBy(c)) - 1).cast("int"))  # fmt: skip
        df = df.join(F.broadcast(values), c, "left")
        df = df.withColumn(c, F.coalesce("_code", F.lit(-1))).drop("_code")
    return df


def _log1p(c: str):
    """log1p of the value clipped at 0, as features.tables computes it; null stays null."""
    from pyspark.sql import functions as F

    x = F.col(c).cast("double")
    return F.when(x.isNotNull(), F.log1p(F.greatest(x, F.lit(0.0))))


def _unique(df, key: str, what: str) -> None:
    if df.count() != df.select(key).distinct().count():
        raise SystemExit(f"{what}: {key} is not unique (features._lookup takes one row per id)")


def tables(spark, prepared: Path):
    """features.tables: users and videos by id."""
    from pyspark.sql import functions as F

    u = _coded(spark.read.parquet(str(prepared / "users.parquet")), ft.USER_CATEGORIES)
    users = u.select(
        "user_id", *ft.USER_CATEGORIES, *(_log1p(c).cast("float").alias(c) for c in ft.USER_NUMBERS)
    )
    v = spark.read.parquet(str(prepared / "videos.parquet"))
    v = _coded(v.withColumn("tag", F.split("tag", ",", 2).getItem(0)), ft.VIDEO_CATEGORIES)
    w, h = F.col("server_width").cast("double"), F.col("server_height").cast("double")
    videos = v.select(
        "video_id",
        *ft.VIDEO_CATEGORIES,
        F.unix_date(F.try_to_date("upload_dt", "yyyy-MM-dd")).cast("double").alias("upload_day"),
        F.when(w > 0, h / w).alias("aspect"),
    )
    _unique(users, "user_id", "users.parquet")
    _unique(videos, "video_id", "videos.parquet")
    return users, videos


def running(per_day, key: str):
    """Each (key, day) row's sums over the key's earlier days: features.Counts.before."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    rows = per_day.groupBy(key, "day").agg(*(F.sum(c).alias(c) for c in COUNTS))
    w = Window.partitionBy(key).orderBy("day").rowsBetween(Window.unboundedPreceding, -1)
    return rows.select(key, "day", *(F.coalesce(F.sum(c).over(w), F.lit(0.0)).alias(f"_{c}") for c in COUNTS))  # fmt: skip


def history(spark, prepared: Path, split: sp.Split):
    """features.history's counts (running sums per user and per video) and prior."""
    from pyspark.sql import functions as F

    std = read(spark, sp.files(prepared, "standard", split.first, split.last), ("user_id", "video_id", "date", *kr.LABELS))  # fmt: skip
    lo, hi = split.ranges()["history"]
    p = (
        std.where(F.col("date").between(lo, hi))
        .agg(F.count("*").alias("n"), *(F.sum(F.col(c).cast("bigint")).alias(c) for c in kr.LABELS))
        .first()
    )
    prior = [p[c] / p["n"] for c in kr.LABELS]  # exact sums over a count: numpy's mean of 0 / 1
    rand = read(spark, sp.files(prepared, "random", split.first, split.last), ("user_id", "video_id"))  # fmt: skip
    out = {}
    for key in ("user_id", "video_id"):
        exposed = std.groupBy(key, "day").agg(
            F.count("*").cast("double").alias("n"),
            *(F.sum(F.col(c).cast("bigint")).cast("double").alias(c) for c in kr.LABELS),
        )
        zeros = rand.select(key, "day").distinct().select(key, "day", *(F.lit(0.0).alias(c) for c in COUNTS))  # fmt: skip
        out[key] = running(exposed.unionByName(zeros), key)
    return out["user_id"], out["video_id"], prior


def _logit(pos, n, prior: float):
    """log(rate / (1 - rate)) of rate = (pos + STRENGTH x prior) / (n + STRENGTH), numpy's
    order of operations; +-inf where numpy divides by zero or takes log(0)."""
    from pyspark.sql import functions as F

    rate = (pos + F.lit(ft.STRENGTH * prior)) / (n + F.lit(ft.STRENGTH))
    inf = float("inf")
    return F.when(rate <= 0, F.lit(-inf)).when(rate >= 1, F.lit(inf)).otherwise(F.log(rate / (1 - rate)))  # fmt: skip


def frames(rows, users, user_days, video_days, prior: list[float]):
    """features.frame for rows of a log: CATEGORICAL as int codes, NUMERIC and COUNTS float."""
    from pyspark.sql import functions as F

    x = (
        rows.join(F.broadcast(users), "user_id", "left")
        .join(F.broadcast(user_days), ["user_id", "day"], "left")
        .join(video_days, ["video_id", "day"], "left")
    )
    duration = F.col("duration_ms").cast("double")
    cols = [
        F.col("user_id"),
        F.col("video_id"),
        F.col("date"),
        *(F.col(c).cast("tinyint").alias(c) for c in kr.LABELS),
        F.col("tab").cast("int").alias("tab"),
        F.expr(sj._fdiv("hourmin", 100)).cast("int").alias("hour"),
        F.when(duration.isNotNull(), F.log1p(F.greatest(duration, F.lit(0.0)) / 1000))
        .cast("float")
        .alias("duration"),  # fmt: skip
        *(F.coalesce(c, F.lit(-1)).cast("int").alias(c) for c in ft.USER_CATEGORIES),
        *(F.col(c) for c in ft.USER_NUMBERS),
        *(F.coalesce(c, F.lit(-1)).cast("int").alias(c) for c in ft.VIDEO_CATEGORIES),
        (F.col("day").cast("double") - F.col("upload_day")).cast("float").alias("age_days"),
        F.col("aspect").cast("float").alias("aspect"),
    ]
    for who in ft.WHO:
        n = F.coalesce(f"_{who}_n", F.lit(0.0))
        cols += [n.cast("float").alias(f"{who}_n"), F.log1p(n).cast("float").alias(f"{who}_n_log")]
        for j, label in enumerate(kr.LABELS):
            pos = F.coalesce(f"_{who}_{label}", F.lit(0.0))
            cols += [pos.cast("float").alias(f"{who}_{label}"), _logit(pos, n, prior[j]).cast("float").alias(f"{who}_{label}_logit")]  # fmt: skip
    return x.select(*cols, "_b", "_r")


def _prefixed(df, key: str, who: str):
    return df.select(key, "day", *(df[f"_{c}"].alias(f"_{who}_{c}") for c in COUNTS))


def write_date(spark, path: Path, users, user_days, video_days, prior, tmp: Path, out: Path) -> int:
    """One date file's frame, rows in the file's order, to `out`; its rows. A date at a time
    keeps each join's shuffle to one day of rows."""
    from pyspark.sql import functions as F

    day = int(ft.days(np.array([int(path.stem)]))[0])
    x = frames(
        read(spark, [path], ft.LOG_COLUMNS),
        users,
        user_days.where(F.col("day") == day),
        video_days.where(F.col("day") == day),
        prior,
    )
    x.repartition(1).sortWithinPartitions("_b", "_r").select(*COLUMNS).write.mode("overwrite").parquet(str(tmp))  # fmt: skip
    (written,) = tmp.glob("*.parquet")
    sj._move(written, out)
    return pq.read_metadata(out).num_rows


def _one_file(df, order: str, tmp: Path, out: Path) -> None:
    df.repartition(1).sortWithinPartitions(order).write.mode("overwrite").parquet(str(tmp))
    (written,) = tmp.glob("*.parquet")
    sj._move(written, out)


def run(
    version: str,
    prepared_root: Path = paths.KUAIRAND_PREPARED,
    split: sp.Split | None = None,
    cpus: int = 2,
    memory_gb: int = 4,
    partitions: int = 64,
    tmp: Path | None = None,
    conf: dict | None = None,
) -> dict:
    t0 = time.monotonic()
    split = split or sp.Split()
    prepared = prepared_root / kr.VERSIONS[version].directory
    if not (prepared / "prepare.json").exists():
        raise SystemExit(f"{prepared} is not prepared: run `make kuairand-spark KUAIRAND={version}`")  # fmt: skip
    tmp = tmp or paths.ROOT / ".cache" / "spark-tmp"
    final, stage = prepared / "samples", prepared / ".samples.partial"
    work = tmp / f"{kr.VERSIONS[version].directory}.samples"
    for p in (stage, work):
        shutil.rmtree(p, ignore_errors=True)
    stage.mkdir(parents=True)

    def say(what: str) -> None:
        print(f"{what}  ({time.monotonic() - t0:.0f} s)", flush=True)

    r = split.ranges()
    spark = sj.session(cpus, memory_gb, partitions, tmp / "spark", conf)
    try:
        import pyspark

        users, videos = tables(spark, prepared)
        _one_file(users, "user_id", work / "users", stage / "users.parquet")
        _one_file(videos, "video_id", work / "videos", stage / "videos.parquet")
        users = spark.read.parquet(str(stage / "users.parquet"))
        videos = spark.read.parquet(str(stage / "videos.parquet"))
        say("tables")
        user_run, video_run, prior = history(spark, prepared, split)
        user_days = _prefixed(user_run, "user_id", "user")
        video_days = _prefixed(video_run, "video_id", "video").join(videos, "video_id", "left")
        video_days.write.mode("overwrite").partitionBy("day").parquet(str(work / "video_days"))
        user_days.write.mode("overwrite").parquet(str(work / "user_days"))
        video_days = spark.read.parquet(str(work / "video_days"))  # a day's rows: one directory
        user_days = spark.read.parquet(str(work / "user_days"))
        say("counts")
        rows: dict[str, dict[str, int]] = {}
        for name, (log, part) in SETS.items():
            (stage / name).mkdir()
            rows[name] = {}
            for path in sp.files(prepared, log, *r[part]):
                out = stage / name / path.name
                rows[name][path.stem] = write_date(spark, path, users, user_days, video_days, prior, work / "date", out)  # fmt: skip
            say(f"wrote     samples/{name}: {sum(rows[name].values()):,} rows in {len(rows[name])} files")  # fmt: skip
        engine = {"spark": pyspark.__version__, "cpus": cpus, "memory_gb": memory_gb, "shuffle_partitions": partitions}  # fmt: skip
    finally:
        spark.stop()
    report = {
        "version": version,
        "split": asdict(split),
        "ranges": r,
        "prior": dict(zip(kr.LABELS, prior, strict=True)),
        "rows": {name: sum(days.values()) for name, days in rows.items()},
        "days": rows,
        "columns": list(COLUMNS),
        "engine": engine,
        "seconds": round(time.monotonic() - t0, 1),
    }
    (stage / "samples.json").write_text(json.dumps(report, indent=1) + "\n")
    if final.exists():
        shutil.rmtree(final)
    stage.rename(final)
    shutil.rmtree(work, ignore_errors=True)
    print("rows      " + ", ".join(f"{k} {v:,}" for k, v in report["rows"].items()))
    print(f"report    {final / 'samples.json'}")
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", choices=list(kr.VERSIONS), default="27K")
    p.add_argument("--cpus", type=int, default=2)
    p.add_argument("--memory-gb", type=int, default=4, help="the container's; the heap is 2 less")
    p.add_argument("--partitions", type=int, default=64, help="shuffle partitions")
    p.add_argument("--tmp", type=Path, help="shuffle and spill files")
    args = p.parse_args(argv)
    run(args.version, cpus=args.cpus, memory_gb=args.memory_gb, partitions=args.partitions, tmp=args.tmp)  # fmt: skip


if __name__ == "__main__":
    main()
