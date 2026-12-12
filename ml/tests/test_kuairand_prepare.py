"""KuaiRand CSV -> Parquet with its checks (ml.deep_ranker.prepare) and the time split
(ml.deep_ranker.split), on the synthetic dataset with problems written into it."""

from __future__ import annotations

import csv
import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ml.deep_ranker import download as dl
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import prepare, split, synthetic

STANDARD_LATE = "data/log_standard_4_22_to_5_08_1k.csv"
RANDOM_1K = "data/log_random_4_22_to_5_08_1k.csv"


def _raw(tmp_path, version="1K", **kw):
    raw = tmp_path / "raw"
    synthetic.write(raw, version, **({"users": 12, "videos": 60, "per_day": 2} | kw))
    return raw, raw / kr.VERSIONS[version].directory


def _rows(path) -> list[list[str]]:
    with path.open(newline="") as f:
        return list(csv.reader(f))


def _write_rows(path, rows) -> None:
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)


def _data_rows(version_dir, kind, version="1K") -> int:
    total = 0
    for rel in kr.VERSIONS[version].files[kind]:
        rows = _rows(version_dir / rel)
        total += len(rows) - (rows[0] == list(kr.LOG_COLUMNS))
    return total


def test_prepare_writes_typed_date_files_and_clean_checks(tmp_path):
    raw, src = _raw(tmp_path)
    report = prepare.run("1K", raw, tmp_path / "out")
    out = tmp_path / "out" / "KuaiRand-1K"

    standard, random = report["logs"]["standard"], report["logs"]["random"]
    assert standard["rows"] == _data_rows(src, "standard_log")
    assert random["rows"] == _data_rows(src, "random_log")
    assert len(standard["outputs"]) == 31 and min(standard["outputs"]) == "20220408"
    assert set(random["outputs"]) <= {f"202204{d}" for d in range(22, 31)} | {f"2022050{d}" for d in range(1, 9)}  # fmt: skip
    assert sum(standard["outputs"].values()) == standard["rows"]

    t = pq.read_table(out / "logs" / "standard" / "20220430.parquet")
    assert t.schema.field("user_id").type == pa.int64()
    assert t.schema.field("is_click").type == pa.int8()
    assert t.schema.field("date").type == pa.int32()
    assert set(t["date"].to_pylist()) == {20220430}
    assert report["log_types"] == {c: str(prepare.LOG_TYPES[c]) for c in kr.LOG_COLUMNS}
    assert not any("fallback" in s for s in report["log_columns"].values())

    for log in (standard, random):
        tm = log["time"]
        assert tm["date_beijing"] == tm["hour_beijing"] == tm["rows"] == log["rows"]
        assert tm["date_utc"] < tm["rows"] and tm["with_minutes"] == 0
        assert log["long_view"]["agree"] == log["long_view"]["rows"] == log["rows"]
        assert sum(v["rows"] for v in log["is_click_by_tab"].values()) == log["rows"]
        assert sum(d["rows"] for d in log["days"].values()) == log["rows"]
        assert log["duplicates"]["rows_with_duplicate_key"] == 0
    assert standard["is_rand"] == {"0": standard["rows"]}
    assert random["is_rand"] == {"1": random["rows"]}
    assert report["coverage"]["log_users_missing_from_table"] == 0
    assert report["coverage"]["log_videos_missing_from_table"] == 0
    assert report["manifest"] is None
    assert report["tables"]["users"]["rows"] == 12 and report["tables"]["videos"]["rows"] == 60
    assert pq.read_table(out / "videos.parquet").schema.field("video_duration").type == pa.float64()
    assert json.loads((out / "prepare.json").read_text())["version"] == "1K"
    assert not (out / "video_statistic.parquet").exists()
    assert report["not_converted"] == list(kr.VERSIONS["1K"].files["video_statistic"])


def write_problems(src) -> tuple[list[str], dict[str, int]]:
    """Problems written into a synthetic 1K: an exact copy of the first row and a row with its
    key but another is_click (at the end of the file), a long_view against its definition, a
    null, a date outside the file's range, a fraction in a random exposure's duration_ms. The
    first row and the column positions."""
    rows = _rows(src / STANDARD_LATE)
    col = {c: i for i, c in enumerate(rows[0])}
    first = rows[1]
    conflicting = list(first)
    conflicting[col["is_click"]] = str(1 - int(first[col["is_click"]]))
    rows[2][col["long_view"]] = str(1 - int(rows[2][col["long_view"]]))  # against its definition
    rows[3][col["play_time_ms"]] = ""  # null
    rows[4][col["date"]] = "20220415"  # outside the file's 4_22..5_08
    _write_rows(src / STANDARD_LATE, [*rows, list(first), conflicting])
    rand = _rows(src / RANDOM_1K)
    rand[1][kr.LOG_COLUMNS.index("duration_ms")] = "1234.5"
    _write_rows(src / RANDOM_1K, rand)
    return first, col


def test_prepare_reports_what_is_wrong_with_the_data(tmp_path):
    raw, src = _raw(tmp_path)
    first, col = write_problems(src)

    report = prepare.run("1K", raw, tmp_path / "out")
    standard = report["logs"]["standard"]
    assert standard["duplicates"] == {
        "key": "user_id, video_id, time_ms",
        "rows_with_duplicate_key": 3,
        "duplicate_keys": 1,
        "exact_copies": 1,
        "keys_with_differing_rows": 1,
    }
    # The exact copy is dropped, the conflicting row kept; the other checks still see both.
    assert standard["exact_copies_dropped"] == 1
    assert sum(standard["outputs"].values()) == standard["rows"] - 1
    day = pq.read_table(
        tmp_path / "out" / "KuaiRand-1K" / "logs" / "standard" / f"{first[col['date']]}.parquet"
    ).to_pandas()
    same = day[(day.user_id == int(first[col["user_id"]])) & (day.time_ms == int(first[col["time_ms"]]))]  # fmt: skip
    assert sorted(same.is_click) == [0, 1]
    lv = standard["long_view"]
    assert lv["rows"] == standard["rows"] - 1 and lv["agree"] == lv["rows"] - 1
    assert report["log_columns"]["play_time_ms"]["nulls"] == 1
    assert standard["time"]["date_beijing"] == standard["time"]["rows"] - 1
    assert standard["files"][STANDARD_LATE]["outside_name_range"] == 1
    assert "20220415" in standard["outputs"]
    assert report["log_columns"]["duration_ms"]["fallback"] == "double"
    assert report["log_types"]["duration_ms"] == "double"
    t = pq.read_table(tmp_path / "out" / "KuaiRand-1K" / "logs" / "random" / "20220422.parquet")
    assert t.schema.field("duration_ms").type == pa.float64()


def test_prepare_compares_rows_with_the_manifest(tmp_path):
    raw, src = _raw(tmp_path)
    check = dl.check(kr.VERSIONS["1K"], src)
    check["files"][STANDARD_LATE]["rows"] += 1
    (raw / "KuaiRand-1K.json").write_text(json.dumps({"check": check}))
    report = prepare.run("1K", raw, tmp_path / "out")
    files = report["logs"]["standard"]["files"]
    assert files[STANDARD_LATE]["same"] is False
    assert files[STANDARD_LATE]["manifest_rows"] == files[STANDARD_LATE]["rows"] + 1
    assert all(f["same"] for rel, f in files.items() if rel != STANDARD_LATE)
    assert report["logs"]["random"]["files"][RANDOM_1K]["same"] is True


def test_prepare_reads_headerless_parts(tmp_path):
    raw, src = _raw(tmp_path, "27K", users=6, videos=30, per_day=1, headerless_parts=True)
    report = prepare.run("27K", raw, tmp_path / "out")
    assert report["logs"]["standard"]["rows"] == _data_rows(src, "standard_log", "27K")
    assert len(report["logs"]["standard"]["files"]) == 4


def test_prepare_gives_the_same_bytes_twice(tmp_path):
    raw, _ = _raw(tmp_path)

    def digests(out):
        root = out / "KuaiRand-1K"
        return {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*.parquet"))
        }

    prepare.run("1K", raw, tmp_path / "a")
    prepare.run("1K", raw, tmp_path / "b")
    assert digests(tmp_path / "a") == digests(tmp_path / "b")


def test_prepare_needs_the_unpacked_version(tmp_path):
    with pytest.raises(SystemExit, match="make kuairand KUAIRAND=Pure"):
        prepare.run("Pure", tmp_path / "raw", tmp_path / "out")


def test_split_parts_cover_the_logs(tmp_path):
    raw, _ = _raw(tmp_path)
    prepared = prepare.run("1K", raw, tmp_path / "out")
    report = split.run("1K", split.Split(), tmp_path / "out")
    parts = report["parts"]
    standard = ("history", "train", "valid", "test")
    assert sum(parts[p]["rows"] for p in standard) == prepared["logs"]["standard"]["rows"]
    random_parts = ("random_train", "random_valid", "random_test")
    assert sum(parts[p]["rows"] for p in random_parts) == prepared["logs"]["random"]["rows"]
    assert report["ranges"]["valid"] == (20220504, 20220505)
    assert parts["train"]["new_users"] == 0.0 and parts["history"]["new_users"] == 1.0
    assert "videos_not_in_train" in parts["test"] and "videos_not_in_train" not in parts["train"]
    assert report["date_files_outside_the_split"] == {"standard": [], "random": []}
    saved = json.loads((tmp_path / "out" / "KuaiRand-1K" / "split.json").read_text())
    assert saved["parts"]["test"]["rows"] == parts["test"]["rows"]


def test_split_boundaries():
    s = split.Split()
    assert s.part(20220421) == "history" and s.part(20220422) == "train"
    assert s.part(20220505) == "valid" and s.part(20220508) == "test"
    assert s.part(20220509) is None and s.part(20220407) is None
    late = split.Split(train_from=20220425, valid_from=20220503, test_from=20220505)
    assert late.ranges()["history"] == (20220408, 20220424)
    assert late.ranges()["valid"] == (20220503, 20220504)
    with pytest.raises(ValueError, match="not in order"):
        split.Split(valid_from=20220420)
    with pytest.raises(ValueError):
        split.Split(test_from=20220431)  # no such day
