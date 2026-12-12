"""KuaiRand through Spark: stage 1's data processing (`ml.deep_ranker.prepare`) for a version whose
logs do not fit in memory (27K: 322 M standard exposures in 24.6 GB of CSV; design §24.3).

`make kuairand-spark KUAIRAND=27K` runs it in the sample job's container (deploy/spark.Dockerfile,
design §7.5: PySpark in local mode) with its resources as parameters: SPARK_CPUS, SPARK_MEMORY
(GB for the container; the JVM's heap gets 2 GB less), SPARK_PARTITIONS (shuffle partitions) and
SPARK_TMP (a host directory for Spark's shuffle and spill files and the job's copy of the logs).
It writes what prepare writes, where prepare writes it (data/processed/kuairand/KuaiRand-<version>/:
logs/<log>/<yyyymmdd>.parquet, users.parquet, videos.parquet, prepare.json), by the same rules:

  * the user and video tables are read as strings and each column converted as `prepare._cast`
    converts it (a value that is not a number keeps the column a string; a declared integer
    column with a fraction or a value outside its type becomes int64, else double);
  * the logs are read once, as doubles, each row with its place in its CSV (file, block, row),
    into a Parquet copy under the temporary directory; the declared types follow from the whole
    copy as in `prepare.scan_logs`, and the checks are computed on it, exact copies included;
  * exact copies (equal in every field) are dropped, the first in file order kept; each date's
    rows go to that date's file, in file order.

prepare.json is prepare's, plus `engine` (Spark's version and the resources). `make
test-kuairand-spark` runs both on the synthetic data, prepare's problem rows included, and
compares every Parquet file (schema and rows) and prepare.json (all but paths, times, engine).

Usage (in the container): python -m ml.deep_ranker.spark_job --version 27K [--cpus 8]
[--memory-gb 6] [--partitions 512] [--tmp /spark-tmp]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from datetime import UTC, datetime
from functools import reduce
from pathlib import Path

import pyarrow as pa

from ml import paths
from ml.deep_ranker import download as dl
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import prepare as pr

ORDER = ("_f", "_b", "_r")  # a row's place: its file (index in the log's list), block, row id
SPARK_TYPES = {"int8": "tinyint", "int32": "int", "int64": "bigint", "double": "double", "string": "string"}  # fmt: skip


def session(cpus: int, memory_gb: int, partitions: int, tmp: Path, conf: dict | None = None):
    from pyspark.sql import SparkSession

    if not os.environ.get("JAVA_HOME") and shutil.which("java") is None:
        raise SystemExit("no Java runtime here: run the job in its container (make kuairand-spark)")
    os.environ["TZ"] = "UTC"
    time.tzset()
    tmp.mkdir(parents=True, exist_ok=True)
    b = (
        SparkSession.builder.master(f"local[{cpus}]")
        .appName("recloop-kuairand")
        .config("spark.driver.memory", f"{max(memory_gb - 2, 1)}g")
        .config("spark.driver.extraJavaOptions", "-Duser.timezone=UTC")
        .config("spark.local.dir", str(tmp))
        .config("spark.sql.shuffle.partitions", str(partitions))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.compression.codec", "zstd")
        # A task's open Parquet writer holds a row group in memory: 32 MB, not 128, for 8 tasks.
        .config("spark.hadoop.parquet.block.size", str(32 << 20))
        # A planned write may sort a task's rows again by the date alone, an order that need not
        # keep the file order within a date: the rows come sorted by (date, place) instead.
        .config("spark.sql.optimizer.plannedWrite.enabled", "false")
        .config("spark.cleaner.periodicGC.interval", "5min")  # shuffle files of finished steps
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")  # progress bars in the logs
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
    )
    for k, v in (conf or {}).items():
        b = b.config(k, v)
    return b.getOrCreate()


def read_csv(spark, path: Path, columns: tuple[str, ...], kind: str, file_index: int):
    """One CSV's `columns` as `kind` (double or string) with each row's place (ORDER), named by
    `prepare._names`'s rule. Strings: "" is null, as pyarrow reads it (quoted too)."""
    from pyspark.sql import functions as F
    from pyspark.sql.types import DoubleType, StringType, StructField, StructType

    names = pr._names(path, columns)
    header = names is None
    if header:
        names = dl.first_row(path)
    missing = [c for c in columns if c not in names]
    if missing:
        raise SystemExit(f"{path.name}: no column {', '.join(missing)}")
    t = DoubleType() if kind == "double" else StringType()
    schema = StructType([StructField(f"_c{i}", t) for i in range(len(names))])  # by position
    df = spark.read.csv(str(path), schema=schema, header=header, mode="FAILFAST", nullValue="")

    def col(c):
        x = F.col(f"_c{names.index(c)}")
        return (x if kind == "double" else F.nullif(x, F.lit(""))).alias(c)

    return df.select(
        *(col(c) for c in columns),
        F.lit(file_index).alias("_f"),
        F.input_file_block_start().alias("_b"),
        F.monotonically_increasing_id().alias("_r"),
    )


def _move(src: Path, dst: Path) -> None:
    shutil.move(str(src), str(dst))  # the temporary directory may be another mount


# --- the tables ----------------------------------------------------------------------------


def table(spark, path: Path, types: dict[str, pa.DataType], work: Path, out: Path):
    """`prepare.convert_table`: a user or video CSV read as strings, each column converted as
    `prepare._cast` converts it, written in file order to `out`; the typed frame and its info."""
    from pyspark.sql import functions as F

    columns = tuple(types)
    df = read_csv(spark, path, columns, "string", 0)
    aggs = []
    for c, declared in types.items():
        if pa.types.is_string(declared):
            continue
        x = F.col(c).try_cast("double")
        aggs += [
            F.count_if(F.col(c).isNotNull() & x.isNull()).alias(f"{c}|bad"),
            F.count_if(x.isNotNull() & (x % 1 != 0)).alias(f"{c}|fraction"),  # NaN % 1 is NaN
            F.min(x).alias(f"{c}|min"),
            F.max(x).alias(f"{c}|max"),
        ]
    s = df.agg(*aggs).first().asDict() if aggs else {}
    final, fallbacks = {}, {}
    for c, declared in types.items():
        if pa.types.is_string(declared):
            final[c] = "string"
        elif s[f"{c}|bad"]:
            final[c] = fallbacks[c] = "string"
        elif pa.types.is_floating(declared):
            final[c] = "double"
        elif not s[f"{c}|fraction"] and pr._fits(declared, s[f"{c}|min"], s[f"{c}|max"]):
            final[c] = str(declared)
        elif not s[f"{c}|fraction"] and pr._fits(pa.int64(), s[f"{c}|min"], s[f"{c}|max"]):
            final[c] = fallbacks[c] = "int64"
        else:
            final[c] = fallbacks[c] = "double"
    number = {
        c: F.col(c).try_cast("double").cast(SPARK_TYPES[t]).alias(c) for c, t in final.items()
    }
    cols = [F.col(c) if final[c] == "string" else number[c] for c in columns]
    tmp = work / out.stem
    df.select(*cols, *ORDER).repartition(1).sortWithinPartitions(*ORDER).select(*columns).write.mode("overwrite").parquet(str(tmp))  # fmt: skip
    (written,) = tmp.glob("*.parquet")
    _move(written, out)
    t = spark.read.parquet(str(out))
    n = t.agg(F.count("*").alias("rows"), *(F.count_if(F.col(c).isNull()).alias(c) for c in columns)).first()  # fmt: skip
    info = {
        "rows": int(n["rows"]),
        "types": final,
        "fallbacks": fallbacks,
        "nulls": {c: int(n[c]) for c in columns if n[c]},
    }
    return t, info


# --- the logs ------------------------------------------------------------------------------


def copy_logs(spark, src: Path, spec: kr.Version, work: Path) -> None:
    """Pass 1: every log CSV as doubles with its rows' places, a Parquet copy per log."""
    from pyspark.sql import DataFrame

    for name, kind in pr.LOGS.items():
        parts = [read_csv(spark, src / rel, kr.LOG_COLUMNS, "double", i) for i, rel in enumerate(spec.files[kind])]  # fmt: skip
        reduce(DataFrame.unionByName, parts).write.mode("overwrite").parquet(str(work / name))


def scan(spark, work: Path) -> tuple[dict[str, str], dict]:
    """`prepare.scan_logs` on the copies: each column's nulls, whether every value is integral,
    its range; the type (Arrow's name) the logs are written with."""
    from pyspark.sql import functions as F

    df = spark.read.parquet(*(str(work / name) for name in pr.LOGS))
    aggs = []
    for c in kr.LOG_COLUMNS:
        x = F.col(c)
        aggs += [
            F.count_if(x.isNull()).alias(f"{c}|nulls"),
            F.min(F.when(x.isNotNull(), (x % 1 == 0).cast("int"))).alias(f"{c}|integral"),
            F.min(x).alias(f"{c}|min"),
            F.max(x).alias(f"{c}|max"),
        ]
    row = df.agg(*aggs).first().asDict()
    types, stats = {}, {}
    for c, declared in pr.LOG_TYPES.items():
        s = {
            "integral": row[f"{c}|integral"] != 0,  # None: every value null
            "min": row[f"{c}|min"],
            "max": row[f"{c}|max"],
            "nulls": int(row[f"{c}|nulls"]),
        }
        if not s["integral"]:
            s["fallback"] = types[c] = "double"
        elif not pr._fits(declared, s["min"], s["max"]):
            s["fallback"] = types[c] = "int64"
        else:
            types[c] = str(declared)
        stats[c] = s
    return types, stats


def typed(spark, work: Path, name: str, types: dict[str, str]):
    from pyspark.sql import functions as F

    df = spark.read.parquet(str(work / name))
    return df.select(*(F.col(c).cast(SPARK_TYPES[types[c]]).alias(c) for c in kr.LOG_COLUMNS), *ORDER)  # fmt: skip


def _fdiv(x: str, n: int) -> str:
    """Floor division of a SQL expression by a positive integer (numpy's //)."""
    return f"((({x}) - pmod({x}, {n})) div {n})"


def _ymd(ms: str) -> str:
    d = f"date_from_unix_date(cast({_fdiv(ms, pr.DAY_MS)} as int))"
    return f"(year({d}) * 10000 + month({d}) * 100 + day({d}))"


def _keyed(rows, names: tuple[str, ...]) -> dict:
    """{str(key): {name: count}} in the key's order, as LogStats.report writes its tables."""
    return {str(r["k"]): {n: int(r[n]) for n in names} for r in sorted(rows, key=lambda r: r["k"])}


def log_checks(t) -> dict:
    """LogStats.report: rows and labels per day, time, long_view, is_click by tab, is_rand."""
    from pyspark.sql import functions as F

    e, labels = F.expr, kr.LABELS
    days = t.groupBy(e("coalesce(`date`, -1)").alias("k")).agg(
        F.count("*").alias("rows"),
        *(F.sum(e(f"cast(coalesce({c}, 0) as bigint)")).alias(c) for c in labels),
    )
    ok = "time_ms is not null and `date` is not null and hourmin is not null"
    bj, hour = f"(time_ms + {pr.BEIJING_MS})", _fdiv("hourmin", 100)
    rounded = _fdiv(f"({bj} + {pr.HOUR_MS // 2})", pr.HOUR_MS)
    time_checks = {
        "rows": ok,
        "date_beijing": f"{ok} and `date` = {_ymd(bj)}",
        "date_utc": f"{ok} and `date` = {_ymd('time_ms')}",
        "hour_beijing": f"{ok} and {hour} = pmod({_fdiv(bj, pr.HOUR_MS)}, 24)",
        "hour_beijing_rounded": f"{ok} and {hour} = pmod({rounded}, 24)",
        "hour_utc": f"{ok} and {hour} = pmod({_fdiv('time_ms', pr.HOUR_MS)}, 24)",
        "with_minutes": f"{ok} and pmod(hourmin, 100) != 0",
    }
    played = "play_time_ms is not null and duration_ms is not null"
    lv_ok = f"{played} and long_view is not null"
    agree = "cast(long_view as bigint) = cast(play_time_ms >= least(duration_ms, 18000) as bigint)"
    short = "duration_ms <= 18000"
    lv_checks = {
        "rows": lv_ok,
        "agree": f"{lv_ok} and {agree}",
        "short": f"{lv_ok} and {short}",
        "agree_short": f"{lv_ok} and {agree} and {short}",
        "zero_duration": f"{lv_ok} and duration_ms = 0",
    }
    row = t.agg(
        *(F.count_if(e(x)).alias(f"t|{k}") for k, x in time_checks.items()),
        *(F.count_if(e(x)).alias(f"l|{k}") for k, x in lv_checks.items()),
    ).first()
    valid = "case when duration_ms <= 7000 then cast(play_time_ms >= duration_ms as int) else cast(play_time_ms > 7000 as int) end"  # fmt: skip
    click = "cast(is_click as bigint)"
    tabs = (
        t.where(e(f"{played} and is_click is not null and tab is not null"))
        .groupBy(F.col("tab").alias("k"))
        .agg(
            F.count("*").alias("rows"),
            F.sum(e(click)).alias("is_click"),
            F.sum(e(valid)).alias("valid_play"),
            F.sum(e(f"cast({click} = {valid} as int)")).alias("agree"),
        )
    )
    rand = t.groupBy(e("coalesce(is_rand, -1)").alias("k")).agg(F.count("*").alias("rows"))
    return {
        "days": _keyed(days.collect(), ("rows", *labels)),
        "time": {k: int(row[f"t|{k}"]) for k in time_checks},
        "long_view": {k: int(row[f"l|{k}"]) for k in lv_checks},
        "is_click_by_tab": _keyed(tabs.collect(), ("rows", "is_click", "valid_play", "agree")),
        "is_rand": {k: v["rows"] for k, v in _keyed(rand.collect(), ("rows",)).items()},
    }


def per_file(t, rels: tuple[str, ...]) -> dict:
    """Rows of each CSV and those whose date is outside the range in its name."""
    from pyspark.sql import functions as F

    d = "coalesce(`date`, -1)"
    cases = " ".join(
        f"when {i} then ({d} < {b[0]} or {d} > {b[1]})"
        for i, rel in enumerate(rels)
        if (b := pr._date_range(Path(rel).name))
    )
    outside = f"case _f {cases} else false end" if cases else "false"
    rows = t.groupBy("_f").agg(F.count("*").alias("rows"), F.count_if(F.expr(outside)).alias("out"))
    got = {r["_f"]: (int(r["rows"]), int(r["out"])) for r in rows.collect()}
    return {
        rel: dict(zip(("rows", "outside_name_range"), got.get(i, (0, 0)), strict=True))
        for i, rel in enumerate(rels)
    }


def distinct(t, work: Path, name: str):
    """Each distinct row once, with how often it occurs and its first place: what is written."""
    from pyspark.sql import functions as F

    g = t.groupBy(*kr.LOG_COLUMNS).agg(F.count("*").alias("_n"), F.min(F.struct(*ORDER)).alias("_o"))  # fmt: skip
    g.write.mode("overwrite").parquet(str(work / f"{name}.distinct"))
    return t.sparkSession.read.parquet(str(work / f"{name}.distinct"))


def duplicates(g, rows: int) -> dict:
    """prepare.duplicates from the distinct rows: keys (nulls as -1) seen more than once."""
    from pyspark.sql import functions as F

    e = F.expr
    k = g.groupBy(
        e("coalesce(user_id, -1)").alias("u"),
        e("coalesce(video_id, -1)").alias("v"),
        e("coalesce(time_ms, -1)").alias("t"),
    ).agg(F.sum("_n").alias("n"), F.count("*").alias("d"))
    r = k.agg(
        F.count_if(e("n > 1")).alias("keys"),
        F.sum(e("case when n > 1 then n else 0 end")).alias("rows"),
        F.count_if(e("d > 1")).alias("differing"),
    ).first()
    return {
        "key": "user_id, video_id, time_ms",
        "rows_with_duplicate_key": int(r["rows"] or 0),
        "duplicate_keys": int(r["keys"]),
        "exact_copies": rows - g.count(),
        "keys_with_differing_rows": int(r["differing"]),
    }


def write_dates(g, work: Path, name: str, out: Path) -> dict[str, int]:
    """The distinct rows to one Parquet file per date, in file order: out/<yyyymmdd>.parquet."""
    from pyspark.sql import functions as F

    g = g.withColumn("_d", F.expr("cast(coalesce(`date`, -1) as bigint)"))
    counts = {int(r["_d"]): int(r["count"]) for r in g.groupBy("_d").count().collect()}
    tmp = work / f"{name}.dates"
    (
        g.repartition(max(1, 4 * len(counts)), "_d")
        .sortWithinPartitions("_d", "_o")
        .select(*kr.LOG_COLUMNS, "_d")
        .write.mode("overwrite")
        .partitionBy("_d")
        .parquet(str(tmp))
    )
    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for d in sorted(counts):
        files = list((tmp / f"_d={d}").glob("*.parquet"))
        if len(files) != 1:  # a date in more than one task: its rows' order would be lost
            raise SystemExit(f"logs/{name}: {len(files)} files for date {d}")
        stem = f"{d:08d}" if d >= 0 else "undated"
        _move(files[0], out / f"{stem}.parquet")
        outputs[stem] = counts[d]
    return outputs


def keys(t):
    """(user_id, video_id, time_ms) of every row, nulls as -1: prepare's u, v, t."""
    from pyspark.sql import functions as F

    return t.select(*(F.expr(f"coalesce({c}, -1)").alias(a) for a, c in zip("uvt", ("user_id", "video_id", "time_ms"), strict=True)))  # fmt: skip


def overlap(standard, random) -> dict:
    """prepare.overlap: random exposures that the standard log has too."""
    from pyspark.sql import functions as F

    first = standard.groupBy("u", "v").agg(F.min("t").alias("first"))
    r = (
        random.join(first, ["u", "v"], "left")
        .agg(
            F.count("*").alias("rows"),
            F.count_if(F.col("first").isNotNull()).alias("pair"),
            F.count_if(F.col("first") < F.col("t")).alias("before"),
        )
        .first()
    )
    return {
        "random_rows": int(r["rows"]),
        "same_key": random.join(standard.distinct(), ["u", "v", "t"], "inner").count(),
        "same_user_video": int(r["pair"]),
        "same_user_video_before": int(r["before"]),
    }


def coverage(logs: list, users, videos) -> dict:
    """prepare.coverage: the logs' users and videos against the tables (their non-null ids)."""
    from pyspark.sql import DataFrame
    from pyspark.sql import functions as F

    u = reduce(DataFrame.union, [k.select("u") for k in logs]).distinct()
    v = reduce(DataFrame.union, [k.select("v") for k in logs]).distinct()
    tu = users.select(F.col("user_id").alias("u")).where("u is not null")
    tv = videos.select(F.col("video_id").alias("v")).where("v is not null")
    return {
        "log_users": u.count(),
        "log_users_missing_from_table": u.join(tu.distinct(), "u", "left_anti").count(),
        "table_users": tu.count(),
        "log_videos": v.count(),
        "log_videos_missing_from_table": v.join(tv.distinct(), "v", "left_anti").count(),
        "table_videos": tv.count(),
        "table_videos_never_exposed": tv.join(v, "v", "left_anti").count(),
    }


# --- the run -------------------------------------------------------------------------------


def run(
    version: str,
    raw: Path = paths.KUAIRAND,
    out: Path = paths.KUAIRAND_PREPARED,
    cpus: int = 2,
    memory_gb: int = 4,
    partitions: int = 64,
    tmp: Path | None = None,
    conf: dict | None = None,
) -> dict:
    """`conf`: more Spark settings (the tests cut the CSVs into small splits)."""
    t0 = time.monotonic()
    spec = kr.VERSIONS[version]
    src = raw / spec.directory
    if not src.is_dir():
        raise SystemExit(f"{src} does not exist: run `make kuairand KUAIRAND={version}` first")
    tmp = tmp or paths.ROOT / ".cache" / "spark-tmp"
    final, stage = out / spec.directory, out / f".{spec.directory}.partial"
    work = tmp / spec.directory
    for p in (stage, work):
        shutil.rmtree(p, ignore_errors=True)
    stage.mkdir(parents=True)

    def say(what: str) -> None:
        print(f"{what}  ({time.monotonic() - t0:.0f} s)", flush=True)

    spark = session(cpus, memory_gb, partitions, tmp / "spark", conf)
    try:
        import pyspark

        engine = {"spark": pyspark.__version__, "cpus": cpus, "memory_gb": memory_gb, "shuffle_partitions": partitions}  # fmt: skip
        csv = {kind: src / spec.files[kind][0] for kind in ("user_features", "video_basic")}
        users, users_info = table(spark, csv["user_features"], pr.USER_TYPES, work, stage / "users.parquet")  # fmt: skip
        videos, videos_info = table(spark, csv["video_basic"], pr.VIDEO_TYPES, work, stage / "videos.parquet")  # fmt: skip
        say(f"tables    users {users_info['rows']:,}, videos {videos_info['rows']:,}")
        copy_logs(spark, src, spec, work)
        say("copied    the logs")
        types, scanned = scan(spark, work)
        manifest = pr._manifest_rows(raw, spec)
        logs, frames = {}, {}
        for name, kind in pr.LOGS.items():
            t = typed(spark, work, name, types)
            files = per_file(t, spec.files[kind])
            for rel, info in files.items():
                expected = None if manifest is None else manifest.get(rel)
                info |= {"manifest_rows": expected, "same": expected == info["rows"]}
            rows = sum(i["rows"] for i in files.values())
            checks = log_checks(t)
            g = distinct(t, work, name)
            dups = duplicates(g, rows)
            outputs = write_dates(g, work, name, stage / "logs" / name)
            dropped = rows - sum(outputs.values())
            logs[name] = {
                "files": files,
                "rows": rows,
                **checks,
                "duplicates": dups,
                "exact_copies_dropped": dropped,
                "outputs": outputs,
            }
            frames[name] = keys(t)
            say(f"wrote     logs/{name}: {rows - dropped:,} rows in {len(outputs)} files ({dropped:,} exact copies dropped)")  # fmt: skip
        report = {
            "version": version,
            "source": str(src),
            "manifest": None if manifest is None else str(raw / f"{spec.directory}.json"),
            "prepared_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "log_types": types,
            "log_columns": scanned,
            "tables": {"users": users_info, "videos": videos_info},
            "logs": logs,
            "overlap": overlap(frames["standard"], frames["random"]),
            "coverage": coverage(list(frames.values()), users, videos),
            "not_converted": list(spec.files["video_statistic"]),
            "seconds": None,
            "engine": engine,
        }
    finally:
        spark.stop()
    report["seconds"] = round(time.monotonic() - t0, 1)
    (stage / "prepare.json").write_text(json.dumps(report, indent=1) + "\n")
    if final.exists():
        shutil.rmtree(final)
    stage.rename(final)
    shutil.rmtree(work, ignore_errors=True)
    for line in pr.summary(report):
        print(line)
    print(f"report    {final / 'prepare.json'}")
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", choices=list(kr.VERSIONS), default="27K")
    p.add_argument("--raw", type=Path, default=paths.KUAIRAND, help="what `make kuairand` wrote")
    p.add_argument("--out", type=Path, default=paths.KUAIRAND_PREPARED)
    p.add_argument("--cpus", type=int, default=2)
    p.add_argument("--memory-gb", type=int, default=4, help="the container's; the heap is 2 less")
    p.add_argument("--partitions", type=int, default=64, help="shuffle partitions")
    p.add_argument("--tmp", type=Path, help="shuffle, spill and the copy of the logs")
    args = p.parse_args(argv)
    run(args.version, args.raw, args.out, args.cpus, args.memory_gb, args.partitions, args.tmp)


if __name__ == "__main__":
    main()
