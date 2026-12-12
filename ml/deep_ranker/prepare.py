"""KuaiRand CSV -> Parquet, with the checks the split and the features rely on.

`make kuairand-prepare KUAIRAND=1K` (or Pure) reads a version `make kuairand` unpacked
(data/raw/kuairand/KuaiRand-<version>/) and writes data/processed/kuairand/KuaiRand-<version>/:

  logs/standard/<yyyymmdd>.parquet   the standard policies' exposures, one file per `date`
  logs/random/<yyyymmdd>.parquet     the random intervention's exposures
  users.parquet, videos.parquet      user_features and video_features_basic
  prepare.json                       what the checks below found

The video_features_statistic files are not converted: they are averages over the whole month,
evaluation days included (leakage, see `kuairand`).

Types are declared (LOG_TYPES, USER_TYPES, VIDEO_TYPES). A first pass over the logs reads every
value as a double and checks that each declared integer column is integral and fits; a column
that does not keeps a wider type (int64, else double) and the report says so. The user and video
tables are read as strings and converted the same way (a column that is not numeric stays a
string). Rows keep the files' order; each goes to the file of its own `date`, and a date outside
its CSV's range (the name's 4_22_to_5_08) is counted.

Exact copies (a row equal in every field to an earlier one) are dropped, the first kept
(design §24.2); an exact copy has the same `date`, so this is done one day's file at a time.
Rows that share (user_id, video_id, time_ms) but differ are kept. The checks below describe the
CSVs as read, copies included; `outputs` and `exact_copies_dropped` describe what was written.
The labels are the CSVs' own columns, never re-derived: the checks only measure how they agree
with the README's definitions.

Checks (prepare.json), per log:
  * rows per CSV against the manifest of `download`; rows and label counts per day; nulls;
  * time: how often `date` / `hourmin` are time_ms's day and hour in Beijing time (UTC+8) or
    UTC, the hour truncated or rounded, and how many hourmin values carry minutes;
  * long_view against its definition, play_time_ms >= min(duration_ms, 18 s);
  * is_click against a valid play (play_time_ms >= duration_ms for videos up to 7 s, else
    > 7 s), per tab: in the single-column UI the two are the same thing;
  * duplicates on (user_id, video_id, time_ms): exact copies and keys with differing rows;
  * is_rand's values, and random exposures that the standard log has too: the same key, or the
    same user and video (at any time, or before the random one);
  * the logs' users and videos missing from the user and video tables.
It holds the logs' keys in memory (~32 bytes a row: ~0.4 GB for 1K), so it is for 1K and Pure;
27K goes through the Spark job.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from ml import paths
from ml.deep_ranker import download as dl
from ml.deep_ranker import kuairand as kr

BLOCK = 64 << 20  # CSV bytes per batch
COMPRESSION = "zstd"
LOGS = {"standard": "standard_log", "random": "random_log"}  # output name -> kind
DAY_MS, HOUR_MS = 86_400_000, 3_600_000
BEIJING_MS = 8 * HOUR_MS

_I8, _I32, _I64, _F64, _STR = pa.int8(), pa.int32(), pa.int64(), pa.float64(), pa.string()
_FLAGS = ("is_click", "is_like", "is_follow", "is_comment", "is_forward", "is_hate", "long_view")
LOG_TYPES = {
    "user_id": _I64, "video_id": _I64, "date": _I32, "hourmin": _I32, "time_ms": _I64,
    **dict.fromkeys(_FLAGS, _I8),
    "play_time_ms": _I64, "duration_ms": _I64, "profile_stay_time": _I64,
    "comment_stay_time": _I64, "is_profile_enter": _I8, "is_rand": _I8, "tab": _I8,
}  # fmt: skip
LOG_TYPES = {c: LOG_TYPES[c] for c in kr.LOG_COLUMNS}  # the README's order
USER_TYPES = {
    "user_id": _I64, "user_active_degree": _STR, "is_lowactive_period": _I8,
    "is_live_streamer": _I8, "is_video_author": _I8,
    **{c: (_STR if c.endswith("_range") else _I64) for c in kr.USER_COLUMNS[5:13]},
    **{f"onehot_feat{i}": _I64 for i in range(18)},
}  # fmt: skip
VIDEO_TYPES = {
    "video_id": _I64, "author_id": _I64, "video_type": _STR, "upload_dt": _STR,
    "upload_type": _STR, "visible_status": _I64, "video_duration": _F64, "server_width": _I64,
    "server_height": _I64, "music_id": _I64, "music_type": _I64, "tag": _STR,
}  # fmt: skip
assert tuple(USER_TYPES) == kr.USER_COLUMNS and tuple(VIDEO_TYPES) == kr.VIDEO_BASIC_COLUMNS

_RANGE = re.compile(r"_(\d+)_(\d+)_to_(\d+)_(\d+)_")


def _names(path: Path, columns: tuple[str, ...]) -> list[str] | None:
    """Column names for a CSV without a header (a later part of a split file; an extra first
    field is a written-out index), None when it has one: download's rule."""
    row = dl.first_row(path)
    if any(c in columns for c in row):
        return None
    return ["__index", *columns] if len(row) == len(columns) + 1 else list(columns)


def _date_range(rel: str) -> tuple[int, int] | None:
    """The yyyymmdd range in a log's name (log_standard_4_22_to_5_08_1k.csv), None if none."""
    m = _RANGE.search(rel)
    if m is None:
        return None
    a, b, c, d = map(int, m.groups())
    return 20220000 + a * 100 + b, 20220000 + c * 100 + d


def _batches(path: Path, columns: tuple[str, ...], types: dict) -> Iterator[pa.RecordBatch]:
    read = pacsv.ReadOptions(block_size=BLOCK, column_names=_names(path, columns))
    convert = pacsv.ConvertOptions(
        column_types=types,
        include_columns=list(columns),
        null_values=[""],
        strings_can_be_null=True,
    )
    try:
        yield from pacsv.open_csv(path, read_options=read, convert_options=convert)
    except pa.ArrowException as e:  # a missing column, a value that does not parse
        raise SystemExit(f"{path.name}: {e}") from e


def _fits(declared: pa.DataType, lo: float | None, hi: float | None) -> bool:
    if lo is None:
        return True
    info = np.iinfo(declared.to_pandas_dtype())
    return info.min <= lo and hi <= info.max


def _cast(col: pa.ChunkedArray | pa.Array, declared: pa.DataType) -> tuple[pa.Array, str | None]:
    """A column of strings or doubles in its declared type, else the closest wider one (int64,
    double, string); the second item names that fallback."""
    if pa.types.is_string(declared):
        return col, None
    try:
        x = pc.cast(col, _F64)
    except pa.ArrowInvalid:
        return col, "string"
    if pa.types.is_floating(declared):
        return x, None
    for target in (declared, _I64):
        try:
            return pc.cast(x, target), (None if target == declared else "int64")
        except pa.ArrowInvalid:  # a fraction, NaN or a value out of range
            continue
    return x, "double"


def convert_table(path: Path, types: dict, out: Path) -> tuple[pa.Table, dict]:
    """A user or video CSV, read as strings and converted column by column, to Parquet."""
    columns = tuple(types)
    batches = list(_batches(path, columns, dict.fromkeys(columns, _STR)))
    table = pa.Table.from_batches(batches, schema=pa.schema([(c, _STR) for c in columns]))
    arrays, fallbacks = [], {}
    for c, declared in types.items():
        arr, fallback = _cast(table[c], declared)
        arrays.append(arr)
        if fallback:
            fallbacks[c] = fallback
    table = pa.table(arrays, names=list(columns))
    pq.write_table(table, out, compression=COMPRESSION)
    info = {
        "rows": table.num_rows,
        "types": {c: str(table.schema.field(c).type) for c in columns},
        "fallbacks": fallbacks,
        "nulls": {c: table[c].null_count for c in columns if table[c].null_count},
    }
    return table, info


# --- the logs ------------------------------------------------------------------------------


def scan_logs(files: list[Path]) -> tuple[pa.Schema, dict]:
    """Pass 1: per column whether every value is integral, its range and nulls, over all the
    log CSVs; the schema the logs are written with."""
    stats = {c: {"integral": True, "min": None, "max": None, "nulls": 0} for c in LOG_TYPES}
    for path in files:
        for batch in _batches(path, kr.LOG_COLUMNS, dict.fromkeys(kr.LOG_COLUMNS, _F64)):
            for c, s in stats.items():
                x = batch.column(c)
                s["nulls"] += x.null_count
                if x.null_count == len(x):
                    continue
                s["integral"] &= pc.all(pc.equal(x, pc.floor(x))).as_py() is not False
                mm = pc.min_max(x)
                lo, hi = mm["min"].as_py(), mm["max"].as_py()
                s["min"] = lo if s["min"] is None else min(s["min"], lo)
                s["max"] = hi if s["max"] is None else max(s["max"], hi)
    fields = []
    for c, declared in LOG_TYPES.items():
        s = stats[c]
        if not s["integral"]:
            s["fallback"], t = "double", _F64
        elif not _fits(declared, s["min"], s["max"]):
            s["fallback"], t = "int64", _I64
        else:
            t = declared
        fields.append((c, t))
    return pa.schema(fields), stats


def _np(batch: pa.RecordBatch, name: str, fill=-1) -> np.ndarray:
    return pc.fill_null(batch.column(name), fill).to_numpy()


def _ok(batch: pa.RecordBatch, *names: str) -> np.ndarray:
    """Rows where none of the columns is null."""
    ok = np.ones(batch.num_rows, dtype=bool)
    for n in names:
        ok &= ~batch.column(n).is_null().to_numpy(zero_copy_only=False)
    return ok


def _yyyymmdd(ms: np.ndarray) -> np.ndarray:
    d = (ms // DAY_MS).astype(np.int64).astype("datetime64[D]")
    month = d.astype("datetime64[M]")
    year = month.astype("datetime64[Y]")
    return (
        (year.astype(np.int64) + 1970) * 10000
        + (month.astype(np.int64) % 12 + 1) * 100
        + (d - month).astype(np.int64)
        + 1
    )


def row_hash(batch: pa.RecordBatch) -> np.ndarray:
    """A 64-bit hash of every field of each row (nulls distinct from zeros)."""
    h = np.zeros(batch.num_rows, dtype=np.uint64)
    for col in batch.columns:
        if pa.types.is_floating(col.type):
            v = pc.fill_null(col, 0.0).to_numpy().view(np.uint64)
        else:
            v = pc.fill_null(col, 0).to_numpy().astype(np.int64).view(np.uint64)
        null = col.is_null().to_numpy(zero_copy_only=False).astype(np.uint64)
        h = h * np.uint64(1_000_003) + v * np.uint64(2) + null
    return h


class LogStats:
    """The checks of one log, accumulated batch by batch."""

    TIME = ("rows", "date_beijing", "date_utc", "hour_beijing", "hour_beijing_rounded",
            "hour_utc", "with_minutes")  # fmt: skip

    def __init__(self):
        self.days: dict[int, np.ndarray] = {}  # date -> rows, is_click, long_view, is_like
        self.tabs: dict[int, np.ndarray] = {}  # tab -> rows, is_click, valid play, agree
        self.time = dict.fromkeys(self.TIME, 0)
        self.long_view = {"rows": 0, "agree": 0, "short": 0, "agree_short": 0, "zero_duration": 0}
        self.is_rand: dict[int, int] = {}
        self.keys: list[tuple[np.ndarray, ...]] = []  # user, video, time_ms, row hash

    @staticmethod
    def _add(table: dict, keys: np.ndarray, *values: np.ndarray) -> None:
        if len(keys) == 0:
            return
        uniq, inv = np.unique(keys, return_inverse=True)
        sums = np.stack(
            [
                np.bincount(inv, weights=np.asarray(v, np.float64), minlength=len(uniq))
                for v in values
            ]
        )
        for i, k in enumerate(uniq.tolist()):
            table[k] = table.get(k, 0) + sums[:, i].astype(np.int64)

    def add(self, b: pa.RecordBatch) -> None:
        n = b.num_rows
        ones = np.ones(n)
        click, lv, like = (_np(b, c, 0).astype(np.int64) for c in kr.LABELS)
        self._add(self.days, _np(b, "date"), ones, click, lv, like)

        ok = _ok(b, "time_ms", "date", "hourmin")
        ms, date, hm = _np(b, "time_ms")[ok], _np(b, "date")[ok], _np(b, "hourmin")[ok]
        bj = ms + BEIJING_MS
        t = self.time
        t["rows"] += int(ok.sum())
        t["date_beijing"] += int((date == _yyyymmdd(bj)).sum())
        t["date_utc"] += int((date == _yyyymmdd(ms)).sum())
        t["hour_beijing"] += int((hm // 100 == bj // HOUR_MS % 24).sum())
        t["hour_beijing_rounded"] += int((hm // 100 == (bj + HOUR_MS // 2) // HOUR_MS % 24).sum())
        t["hour_utc"] += int((hm // 100 == ms // HOUR_MS % 24).sum())
        t["with_minutes"] += int((hm % 100 != 0).sum())

        played = _ok(b, "play_time_ms", "duration_ms")
        play, dur = _np(b, "play_time_ms"), _np(b, "duration_ms")
        ok = played & _ok(b, "long_view")
        agree = lv[ok] == (play[ok] >= np.minimum(dur[ok], 18_000))
        short = dur[ok] <= 18_000
        s = self.long_view
        s["rows"] += int(ok.sum())
        s["agree"] += int(agree.sum())
        s["short"] += int(short.sum())
        s["agree_short"] += int((agree & short).sum())
        s["zero_duration"] += int((dur[ok] == 0).sum())

        ok = played & _ok(b, "is_click", "tab")
        valid = np.where(dur <= 7_000, play >= dur, play > 7_000)[ok]
        c = click[ok]
        self._add(self.tabs, _np(b, "tab")[ok], np.ones(len(c)), c, valid, c == valid)

        uniq, counts = np.unique(_np(b, "is_rand"), return_counts=True)
        for k, count in zip(uniq.tolist(), counts.tolist(), strict=True):
            self.is_rand[k] = self.is_rand.get(k, 0) + count
        self.keys.append((_np(b, "user_id"), _np(b, "video_id"), _np(b, "time_ms"), row_hash(b)))

    def frame(self) -> pd.DataFrame:
        """The keys and row hashes of every row: columns u, v, t, h."""
        if not self.keys:
            return pd.DataFrame({c: np.empty(0, np.int64) for c in "uvth"})
        cols = [np.concatenate(k) for k in zip(*self.keys, strict=True)]
        return pd.DataFrame(dict(zip("uvth", cols, strict=True)))

    def report(self) -> dict:
        def table(d: dict, names: tuple[str, ...]) -> dict:
            return {str(k): dict(zip(names, map(int, d[k]), strict=True)) for k in sorted(d)}

        return {
            "days": table(self.days, ("rows", *kr.LABELS)),
            "time": self.time,
            "long_view": self.long_view,
            "is_click_by_tab": table(self.tabs, ("rows", "is_click", "valid_play", "agree")),
            "is_rand": {str(k): v for k, v in sorted(self.is_rand.items())},
        }


def duplicates(df: pd.DataFrame) -> dict:
    key = ["u", "v", "t"]
    dup = df.duplicated(key, keep=False)
    rows = df[dup]
    return {
        "key": "user_id, video_id, time_ms",
        "rows_with_duplicate_key": int(dup.sum()),
        "duplicate_keys": int(len(rows.drop_duplicates(key))),
        "exact_copies": int(df.duplicated([*key, "h"]).sum()),  # rows repeating an earlier one
        "keys_with_differing_rows": int((rows.groupby(key)["h"].nunique() > 1).sum()),
    }


def overlap(standard: pd.DataFrame, random: pd.DataFrame) -> dict:
    """Random exposures that the standard log has too."""
    key = ["u", "v", "t"]
    same_key = random[key].merge(standard[key].drop_duplicates(), on=key, how="inner")
    first = standard.groupby(["u", "v"], sort=False)["t"].min().rename("first")
    pair = random.join(first, on=["u", "v"])
    return {
        "random_rows": len(random),
        "same_key": len(same_key),
        "same_user_video": int(pair["first"].notna().sum()),
        "same_user_video_before": int((pair["first"] < pair["t"]).sum()),
    }


def coverage(logs: dict[str, pd.DataFrame], users: pa.Table, videos: pa.Table) -> dict:
    u = np.unique(np.concatenate([df["u"].to_numpy() for df in logs.values()]))
    v = np.unique(np.concatenate([df["v"].to_numpy() for df in logs.values()]))
    table_u = pc.drop_null(users["user_id"]).to_numpy()
    table_v = pc.drop_null(videos["video_id"]).to_numpy()
    return {
        "log_users": len(u),
        "log_users_missing_from_table": int((~np.isin(u, table_u)).sum()),
        "table_users": len(table_u),
        "log_videos": len(v),
        "log_videos_missing_from_table": int((~np.isin(v, table_v)).sum()),
        "table_videos": len(table_v),
        "table_videos_never_exposed": int((~np.isin(table_v, v)).sum()),
    }


def write_log(files: list[Path], src: Path, schema: pa.Schema, out: Path):
    """Pass 2: the log CSVs of one kind to one Parquet file per date, and their checks."""
    out.mkdir(parents=True, exist_ok=True)
    writers: dict[int, pq.ParquetWriter] = {}
    rows_out: dict[int, int] = {}
    stats, per_file = LogStats(), {}
    try:
        for path in files:
            rows, outside = 0, 0
            bounds = _date_range(path.name)
            for raw in _batches(path, kr.LOG_COLUMNS, dict.fromkeys(kr.LOG_COLUMNS, _F64)):
                b = pa.RecordBatch.from_arrays(
                    [pc.cast(raw.column(f.name), f.type) for f in schema], schema=schema
                )
                stats.add(b)
                rows += b.num_rows
                date = _np(b, "date")
                if bounds:
                    outside += int(((date < bounds[0]) | (date > bounds[1])).sum())
                for d in np.unique(date).tolist():
                    if d not in writers:
                        name = f"{d:08d}.parquet" if d >= 0 else "undated.parquet"
                        writers[d] = pq.ParquetWriter(out / name, schema, compression=COMPRESSION)
                    part = b.filter(pa.array(date == d))
                    writers[d].write_batch(part)
                    rows_out[d] = rows_out.get(d, 0) + part.num_rows
            per_file[str(path.relative_to(src))] = {"rows": rows, "outside_name_range": outside}
    finally:
        for w in writers.values():
            w.close()
    outputs = {f"{d:08d}" if d >= 0 else "undated": n for d, n in sorted(rows_out.items())}
    return stats, per_file, outputs


def drop_exact_copies(out: Path, schema: pa.Schema) -> tuple[int, dict[str, int]]:
    """Rewrite each day's file without the rows that repeat an earlier one in every field."""
    dropped, outputs = 0, {}
    for path in sorted(out.glob("*.parquet")):
        df = pq.read_table(path).to_pandas()
        keep = ~df.duplicated()
        if not keep.all():
            table = pa.Table.from_pandas(df[keep], schema=schema, preserve_index=False)
            pq.write_table(table, path, compression=COMPRESSION)
        dropped += int((~keep).sum())
        outputs[path.stem] = int(keep.sum())
    return dropped, outputs


# --- the run -------------------------------------------------------------------------------


def _manifest_rows(raw: Path, version: kr.Version) -> dict[str, int] | None:
    path = raw / f"{version.directory}.json"
    if not path.exists():
        return None
    files = json.loads(path.read_text()).get("check", {}).get("files", {})
    return {rel: info["rows"] for rel, info in files.items() if "rows" in info}


def run(version: str, raw: Path = paths.KUAIRAND, out: Path = paths.KUAIRAND_PREPARED) -> dict:
    t0 = time.monotonic()
    spec = kr.VERSIONS[version]
    src = raw / spec.directory
    if not src.is_dir():
        raise SystemExit(f"{src} does not exist: run `make kuairand KUAIRAND={version}` first")
    final = out / spec.directory
    stage = out / f".{spec.directory}.partial"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)

    def csvs(kind: str) -> list[Path]:
        return [src / rel for rel in spec.files[kind]]

    users, users_info = convert_table(*csvs("user_features"), USER_TYPES, stage / "users.parquet")
    videos, videos_info = convert_table(*csvs("video_basic"), VIDEO_TYPES, stage / "videos.parquet")
    print(f"tables    users {users.num_rows:,}, videos {videos.num_rows:,}", flush=True)

    schema, scanned = scan_logs([p for kind in LOGS.values() for p in csvs(kind)])
    manifest = _manifest_rows(raw, spec)
    logs, frames = {}, {}
    for name, kind in LOGS.items():
        stats, per_file, _ = write_log(csvs(kind), src, schema, stage / "logs" / name)
        for rel, info in per_file.items():
            expected = None if manifest is None else manifest.get(rel)
            info |= {"manifest_rows": expected, "same": expected == info["rows"]}
        frames[name] = stats.frame()
        dups = duplicates(frames[name])
        dropped, outputs = drop_exact_copies(stage / "logs" / name, schema)
        if dropped != dups["exact_copies"]:  # the row hash and pandas disagree on what a copy is
            raise SystemExit(f"logs/{name}: dropped {dropped} rows, {dups['exact_copies']} exact copies")  # fmt: skip
        logs[name] = {
            "files": per_file,
            "rows": sum(i["rows"] for i in per_file.values()),
            **stats.report(),
            "duplicates": dups,
            "exact_copies_dropped": dropped,
            "outputs": outputs,
        }
        print(f"wrote     logs/{name}: {sum(outputs.values()):,} rows in {len(outputs)} files ({dropped:,} exact copies dropped)", flush=True)  # fmt: skip

    report = {
        "version": version,
        "source": str(src),
        "manifest": None if manifest is None else str(raw / f"{spec.directory}.json"),
        "prepared_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "log_types": {f.name: str(f.type) for f in schema},
        "log_columns": scanned,
        "tables": {"users": users_info, "videos": videos_info},
        "logs": logs,
        "overlap": overlap(frames["standard"], frames["random"]),
        "coverage": coverage(frames, users, videos),
        "not_converted": list(spec.files["video_statistic"]),
        "seconds": round(time.monotonic() - t0, 1),
    }
    (stage / "prepare.json").write_text(json.dumps(report, indent=1) + "\n")
    if final.exists():
        shutil.rmtree(final)
    stage.rename(final)
    for line in summary(report):
        print(line)
    print(f"report    {final / 'prepare.json'}")
    return report


def _share(n: int, d: int) -> str:
    return f"{n / d:.1%}" if d else "-"


def summary(report: dict) -> list[str]:
    lines = []
    for name, log in report["logs"].items():
        t, lv = log["time"], log["long_view"]
        mismatched = [rel for rel, f in log["files"].items() if f["manifest_rows"] is not None and not f["same"]]  # fmt: skip
        lines += [
            f"{name:9} {log['rows']:,} rows, {len(log['days'])} days"
            + (f"; rows differ from the manifest: {mismatched}" if mismatched else ""),
            f"          date = Beijing day {_share(t['date_beijing'], t['rows'])}, UTC day "
            f"{_share(t['date_utc'], t['rows'])}; hourmin = Beijing hour "
            f"{_share(t['hour_beijing'], t['rows'])} (rounded "
            f"{_share(t['hour_beijing_rounded'], t['rows'])}), UTC hour "
            f"{_share(t['hour_utc'], t['rows'])}; with minutes {_share(t['with_minutes'], t['rows'])}",
            f"          long_view as defined {_share(lv['agree'], lv['rows'])}; "
            f"duplicate keys {log['duplicates']['duplicate_keys']:,}; is_rand {log['is_rand']}",
        ]  # fmt: skip
        tabs = log["is_click_by_tab"]
        agree = {k: _share(v["agree"], v["rows"]) for k, v in tabs.items()}
        lines.append(f"          is_click = valid play by tab: {agree}")
    o, c = report["overlap"], report["coverage"]
    lines.append(
        f"overlap   random rows also in the standard log: same key {o['same_key']:,}, same user "
        f"and video {o['same_user_video']:,} (before {o['same_user_video_before']:,})"
    )
    lines.append(
        f"coverage  users missing from the table {c['log_users_missing_from_table']:,} of "
        f"{c['log_users']:,}; videos {c['log_videos_missing_from_table']:,} of {c['log_videos']:,}"
    )
    fallbacks = {c: s["fallback"] for c, s in report["log_columns"].items() if "fallback" in s}
    for table, info in report["tables"].items():
        fallbacks |= {f"{table}.{c}": t for c, t in info["fallbacks"].items()}
    if fallbacks:
        lines.append(f"types     not as declared: {fallbacks}")
    return lines


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", choices=list(kr.VERSIONS), default="1K")
    p.add_argument("--raw", type=Path, default=paths.KUAIRAND, help="what `make kuairand` wrote")
    p.add_argument("--out", type=Path, default=paths.KUAIRAND_PREPARED)
    args = p.parse_args(argv)
    run(args.version, args.raw, args.out)


if __name__ == "__main__":
    main()
