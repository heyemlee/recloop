"""KuaiRand: the pinned record, the synthetic dataset and the download / unpack / check steps
(ml.deep_ranker). The archives are synthetic and served by a fake opener: no network."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import tarfile
from datetime import datetime

import pytest

from ml.deep_ranker import download as dl
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import synthetic


class Response(io.BytesIO):
    def __init__(self, body: bytes, status: int, headers: dict, drop_after: int | None):
        super().__init__(body)
        self.status, self.headers, self.drop_after = status, headers, drop_after

    def read(self, n: int = -1) -> bytes:
        if self.drop_after is not None:
            if self.tell() >= self.drop_after:
                raise ConnectionResetError("connection dropped")
            n = self.drop_after - self.tell() if n < 0 else min(n, self.drop_after - self.tell())
        return super().read(n)


class Server:
    """urlopen's stand-in: serves `data`, honours Range unless `ranges` is off, and drops the
    connection of the i-th response after drops[i] bytes."""

    def __init__(self, data: bytes, ranges: bool = True, drops: tuple = ()):
        self.data, self.ranges, self.drops = data, ranges, list(drops)
        self.requests: list[str | None] = []

    def __call__(self, req, timeout):
        asked = req.get_header("Range")
        self.requests.append(asked)
        start = int(asked.removeprefix("bytes=").rstrip("-")) if asked and self.ranges else 0
        total = len(self.data)
        headers = {"Content-Range": f"bytes {start}-{total - 1}/{total}"} if start else {}
        drop = self.drops.pop(0) if self.drops else None
        return Response(self.data[start:], 206 if start else 200, headers, drop)


def _no_sleep(_: float) -> None:
    pass


def _data_rows(path, columns) -> int:
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    return len(rows) - (rows[0] == list(columns))


def _archive(tmp_path, version: str = "1K", **kw) -> tuple[bytes, kr.Version]:
    """A synthetic version packed like the real archive, and its spec pinned to it."""
    root = synthetic.write(tmp_path / "src", version, users=6, videos=30, **kw)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(root, arcname=root.name)
    data = buf.getvalue()
    spec = kr.VERSIONS[version]
    rows = {
        kind: sum(_data_rows(root / rel, kr.COLUMNS[kind]) for rel in spec.files[kind])
        for kind in ("standard_log", "random_log", "user_features")
    }
    archive = dataclasses.replace(
        spec.archive,
        size=len(data),
        md5=hashlib.md5(data).hexdigest(),
        sha256=hashlib.sha256(data).hexdigest(),
    )
    pinned = dataclasses.replace(
        spec,
        archive=archive,
        unpacked_bytes=10_000,
        standard_rows=rows["standard_log"],
        random_rows=rows["random_log"],
        users=rows["user_features"],
    )
    return data, pinned


def test_versions_match_the_record_and_readme():
    v = kr.VERSIONS
    assert {k: (x.archive.size, x.archive.md5) for k, x in v.items()} == {
        "1K": (1_135_436_720, "6b0b9c8222d67fcd4c676218edca3f1f"),
        "27K": (9_892_191_178, "3e3c799a24e2d23a4d2c757fbf9adf59"),
        "Pure": (47_432_272, "0820331067a3784d9691136f772b35a7"),
    }
    assert v["1K"].archive.url == "https://zenodo.org/records/10439422/files/KuaiRand-1K.tar.gz"
    # the README's counts: 30 user features, 62 video features (basic + statistic), no ids
    assert len(kr.USER_COLUMNS) - 1 == 30
    assert len(kr.VIDEO_BASIC_COLUMNS) - 1 + len(kr.VIDEO_STATISTIC_COLUMNS) - 1 == 62
    assert all(len(set(c)) == len(c) for c in kr.COLUMNS.values())
    assert {*kr.LABELS, "is_rand", "time_ms", "tab"} <= set(kr.LOG_COLUMNS)
    assert len(v["27K"].files["standard_log"]) == 4
    assert len(v["27K"].files["video_statistic"]) == 3
    for x in v.values():
        rels = [rel for _, rel in x.paths()]
        assert len(rels) == len(set(rels)) == 6 + (x.key == "27K") * 4


def test_synthetic_has_the_layout_and_the_label_definitions(tmp_path):
    spec = kr.VERSIONS["1K"]
    root = synthetic.write(tmp_path / "a", users=8, videos=40)
    for kind, rel in spec.paths():
        with (root / rel).open(newline="") as f:
            rows = list(csv.DictReader(f))
        assert rows and list(rows[0]) == list(kr.COLUMNS[kind])
        if not kind.endswith("_log"):
            continue
        days = set()
        for r in rows:
            play, duration = int(r["play_time_ms"]), int(r["duration_ms"])
            assert int(r["long_view"]) == (play >= min(duration, 18_000))
            assert r["is_rand"] == str(int(kind == "random_log"))
            t = datetime.fromtimestamp(int(r["time_ms"]) / 1000, synthetic.BEIJING)
            assert (int(r["date"]), int(r["hourmin"])) == (int(f"{t:%Y%m%d}"), t.hour * 100)
            days.add(r["date"])
        assert min(days) == ("20220408" if "4_08_to_4_21" in rel else "20220422")
        assert max(days) == ("20220421" if "4_08_to_4_21" in rel else "20220508")
    again = synthetic.write(tmp_path / "b", users=8, videos=40)
    assert all((root / r).read_bytes() == (again / r).read_bytes() for _, r in spec.paths())


def test_fetch_resumes_after_a_dropped_connection(tmp_path):
    data = bytes(range(256)) * 4096
    archive = kr.Archive("x.tar.gz", len(data), hashlib.md5(data).hexdigest())
    server = Server(data, drops=(len(data) // 3,))
    got = dl.fetch(archive, tmp_path / "x.tar.gz", server, _no_sleep, quiet=True)
    assert (tmp_path / "x.tar.gz").read_bytes() == data
    assert server.requests == [None, f"bytes={len(data) // 3}-"]
    assert got["sha256"] == hashlib.sha256(data).hexdigest()
    assert not (tmp_path / "x.tar.gz.part").exists()


def test_fetch_starts_over_when_the_server_ignores_the_range(tmp_path):
    data = bytes(range(256)) * 4096
    archive = kr.Archive("x.tar.gz", len(data), hashlib.md5(data).hexdigest())
    server = Server(data, ranges=False, drops=(1000,))
    dl.fetch(archive, tmp_path / "x.tar.gz", server, _no_sleep, quiet=True)
    assert (tmp_path / "x.tar.gz").read_bytes() == data
    assert server.requests == [None, "bytes=1000-"]


def test_fetch_keeps_a_short_download_and_sets_a_wrong_one_aside(tmp_path, monkeypatch):
    data = bytes(range(256)) * 4096
    good = kr.Archive("x.tar.gz", len(data), hashlib.md5(data).hexdigest())
    monkeypatch.setattr(dl, "RETRIES", 2)
    with pytest.raises(SystemExit, match="stopped at 2,000 of"):
        dl.fetch(good, tmp_path / "x.tar.gz", Server(data, drops=(1000, 1000)), _no_sleep, True)
    assert (tmp_path / "x.tar.gz.part").read_bytes() == data[:2000]  # resumable

    wrong = dataclasses.replace(good, md5="0" * 32)
    with pytest.raises(SystemExit, match="does not match the record"):
        dl.fetch(wrong, tmp_path / "x.tar.gz", Server(data), _no_sleep, quiet=True)
    assert (tmp_path / "x.tar.gz.bad").read_bytes() == data
    assert not (tmp_path / "x.tar.gz").exists() and not (tmp_path / "x.tar.gz.part").exists()


def test_run_downloads_unpacks_checks_then_skips(tmp_path):
    data, spec = _archive(tmp_path)
    server, root = Server(data), tmp_path / "kuairand"
    m = dl.run(spec, root, opener=server, sleep=_no_sleep, quiet=True)
    assert m["check"]["ok"] and m["archive"]["md5"] == spec.archive.md5
    assert all(c["same"] for c in m["check"]["counts"].values())
    assert set(m["check"]["files"]) == {rel for _, rel in spec.paths()}
    assert (root / "KuaiRand-1K.json").exists() and not (root / ".KuaiRand-1K.partial").exists()

    again = dl.run(spec, root, opener=server, quiet=True)  # nothing fetched, nothing re-read
    assert server.requests == [None] and again["checked_at"] == m["checked_at"]

    dl.run(spec, root, delete_archive=True, opener=server, quiet=True)
    assert not (root / spec.archive.name).exists()
    checked = dl.run(spec, root, recheck=True, opener=server, quiet=True)
    assert checked["archive"]["deleted"] and checked["archive"]["md5"] == spec.archive.md5
    assert checked["check"]["ok"] and server.requests == [None]


def test_run_reports_a_different_count_and_fails_on_a_missing_column(tmp_path):
    data, spec = _archive(tmp_path)
    off = dataclasses.replace(spec, random_rows=spec.random_rows + 1)
    root = tmp_path / "kuairand"
    m = dl.run(off, root, opener=Server(data), quiet=True)
    assert m["check"]["ok"] and not m["check"]["counts"]["random_rows"]["same"]

    path = root / spec.directory / spec.files["user_features"][0]
    head, rest = path.read_text().split("\n", 1)
    path.write_text(head.replace("register_days_range", "renamed") + "\n" + rest)
    with pytest.raises(SystemExit, match=r"missing columns \['register_days_range'\]"):
        dl.run(off, root, recheck=True, quiet=True)


def test_run_accepts_headerless_later_parts(tmp_path):
    data, spec = _archive(tmp_path, "27K", headerless_parts=True)
    m = dl.run(spec, tmp_path / "kuairand", opener=Server(data), quiet=True)
    assert m["check"]["ok"] and all(c["same"] for c in m["check"]["counts"].values())
    files = m["check"]["files"]
    assert files["data/log_standard_4_08_to_4_21_27k_part2.csv"]["header"] is False
    assert files["data/log_standard_4_08_to_4_21_27k_part1.csv"]["header"] is True


def test_run_checks_free_space_before_downloading(tmp_path, monkeypatch):
    data, spec = _archive(tmp_path)
    server = Server(data)
    monkeypatch.setattr(dl.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 10}))
    with pytest.raises(SystemExit, match="GB are free"):
        dl.run(spec, tmp_path / "kuairand", opener=server, quiet=True)
    assert server.requests == []


def test_download_only_leaves_the_archive_packed(tmp_path):
    data, spec = _archive(tmp_path)
    root = tmp_path / "kuairand"
    m = dl.run(spec, root, download_only=True, opener=Server(data), quiet=True)
    assert m["archive"]["md5"] == spec.archive.md5 and "check" not in m
    assert (root / spec.archive.name).exists() and not (root / spec.directory).exists()


def _tar(members: list[tuple[tarfile.TarInfo, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for info, payload in members:
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


@pytest.mark.parametrize(
    "name,linkname",
    [("KuaiRand-1K/../../evil.csv", None), ("KuaiRand-1K/data/link.csv", "/etc/passwd")],
)
def test_unpack_refuses_members_that_leave_the_tree(tmp_path, name, linkname):
    info = tarfile.TarInfo(name)
    if linkname:
        info.type, info.linkname = tarfile.SYMTYPE, linkname
    path = tmp_path / "a.tar.gz"
    path.write_bytes(_tar([(info, b"" if linkname else b"x")]))
    with pytest.raises(SystemExit, match="refused member"):
        dl.unpack(path, kr.VERSIONS["1K"], tmp_path / "out")
    assert not (tmp_path / "evil.csv").exists() and not (tmp_path / "out" / "KuaiRand-1K").exists()


def test_unpack_extracts_only_the_version_tree(tmp_path):
    path = tmp_path / "a.tar.gz"
    path.write_bytes(_tar([(tarfile.TarInfo("other/evil.csv"), b"x")]))
    with pytest.raises(SystemExit, match="has no KuaiRand-1K/ directory"):
        dl.unpack(path, kr.VERSIONS["1K"], tmp_path / "out")
    assert not (tmp_path / "out" / "other").exists()
