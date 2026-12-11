"""Download, verify and unpack KuaiRand: `make kuairand` (KUAIRAND=1K | 27K | Pure).

  1. The version's .tar.gz from Zenodo into data/raw/kuairand/ (RECLOOP_KUAIRAND_DIR moves the
     directory). A broken download is resumed with an HTTP Range request (from the start if
     the server ignores it) and retried; the file must have the record's size and MD5, and
     the SHA-256 pinned in `kuairand.py` once there is one (the first download prints it).
  2. Unpacked in one pass over the gzip stream into a staging directory, then renamed into
     place: only members under KuaiRand-<version>/ are extracted, through tarfile's "data"
     filter (no absolute paths, no "..", no links that leave the tree, no device files).
  3. Checked against the README (`kuairand.py`): every CSV of the version is there with the
     README's columns, and the logs and the user table are counted against its statistics.
     A missing file or column fails the run; a count that differs is reported and recorded.
  4. Recorded in KuaiRand-<version>.json next to the directory: the archive's size, MD5 and
     SHA-256, every file's size, header and rows, the counts against the README.

Every step is skipped when its result is already there: an archive already verified, a
directory whose files still have the sizes the manifest recorded. --check re-reads them.
--delete-archive removes the archive once the files have checked out; the manifest keeps its
checksums. Free space is checked before downloading and before unpacking.

Usage: python -m ml.deep_ranker.download [--version 1K] [--check] [--delete-archive]
                                         [--download-only] [--dir DIR]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import shutil
import sys
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from ml import paths
from ml.deep_ranker import kuairand as kr

CHUNK = 1 << 20
RETRIES = 6
SPACE_MARGIN = 1.1  # free space must exceed what a step writes by 10%
USER_AGENT = "recloop-data/0.1"


def digests(path: Path) -> tuple[str, str]:
    """(MD5, SHA-256) of a file, read once."""
    md5, sha = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 * CHUNK):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def need_space(where: Path, nbytes: int, what: str) -> None:
    free = shutil.disk_usage(where).free
    if free < nbytes * SPACE_MARGIN:
        raise SystemExit(
            f"{what} needs {nbytes / 1e9:.1f} GB (+10%) in {where}, {free / 1e9:.1f} GB are free: "
            "free some space or point RECLOOP_KUAIRAND_DIR at another disk"
        )


# --- 1. download ---------------------------------------------------------------------------


def _copy(resp, out, have: int, total: int, quiet: bool) -> None:
    t0, start, step = time.monotonic(), have, max(total // 20, 1)
    mark = (have // step + 1) * step
    while block := resp.read(CHUNK):
        out.write(block)
        have += len(block)
        if not quiet and have >= mark:
            rate = (have - start) / max(time.monotonic() - t0, 1e-6)
            print(f"          {have / total:6.1%}  {have / 1e9:6.2f} of {total / 1e9:.2f} GB, "
                  f"{rate / 1e6:.1f} MB/s", flush=True)  # fmt: skip
            mark += step


def fetch(
    archive: kr.Archive,
    dest: Path,
    opener: Callable = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
    quiet: bool = False,
) -> dict:
    """Download `archive` to `dest` through `dest.part`; returns its checksums.

    A `.part` that is still short when the attempts run out stays, and the next run resumes
    it. A complete one that fails the check is moved to `.bad` (kept for a look), so the next
    run starts over.
    """
    part = dest.with_name(dest.name + ".part")
    error: Exception | None = None
    for attempt in range(1, RETRIES + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > archive.size:
            part.unlink()
            have = 0
        if have == archive.size:
            break
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        if not quiet:
            what = f"resume at {have / 1e9:.2f} GB" if have else f"{archive.size / 1e9:.2f} GB"
            print(f"download  {archive.url}  ({what})", flush=True)
        try:
            with opener(urllib.request.Request(archive.url, headers=headers), timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if have and status == 206:
                    got = resp.headers.get("Content-Range", "")
                    if not got.startswith(f"bytes {have}-"):
                        part.unlink()  # not the bytes we asked for: start over
                        raise OSError(f"asked for bytes {have}-, got Content-Range {got!r}")
                elif have:
                    have = 0  # the server sent the whole file: start over
                with part.open("ab" if have else "wb") as out:
                    _copy(resp, out, have, archive.size, quiet)
        except (OSError, http.client.HTTPException) as e:
            error = e
            code = e.code if isinstance(e, urllib.error.HTTPError) else None
            if code == 416 and part.exists():
                part.unlink()  # our range is past the end: the partial file is not this archive
            elif code is not None and 400 <= code < 500 and code not in (408, 429):
                break  # not found, forbidden, ...: asking again will not help
            if attempt < RETRIES:
                wait = min(60, 2**attempt)
                print(f"retry     {e!r}; again in {wait} s", flush=True)
                sleep(wait)
    size = part.stat().st_size if part.exists() else 0
    if size < archive.size:
        raise SystemExit(
            f"download of {archive.url} stopped at {size:,} of {archive.size:,} bytes "
            f"(last error: {error!r}); run again to resume"
        )
    md5, sha256 = digests(part)
    if size != archive.size or md5 != archive.md5 or archive.sha256 not in (None, sha256):
        bad = part.with_name(dest.name + ".bad")
        part.replace(bad)
        raise SystemExit(
            f"{archive.name} does not match the record\n"
            f"  expected {archive.size} bytes, md5 {archive.md5}"
            + (f", sha256 {archive.sha256}" if archive.sha256 else "")
            + f"\n  got      {size} bytes, md5 {md5 or '-'}, sha256 {sha256 or '-'}\n"
            f"  kept at  {bad}; the next run downloads it again"
        )
    part.replace(dest)
    if not quiet:
        print(f"verified  {dest.name}: md5 {md5}, sha256 {sha256}")
        if archive.sha256 is None:
            print(f"          (pin sha256 {sha256!r} in ml/deep_ranker/kuairand.py)")
    return {"name": archive.name, "size": size, "md5": md5, "sha256": sha256}


def verify_archive(archive: kr.Archive, path: Path) -> dict | None:
    """Checksums of an archive already on disk, or None if it is not this archive."""
    if not path.exists() or path.stat().st_size != archive.size:
        return None
    md5, sha256 = digests(path)
    if md5 != archive.md5 or archive.sha256 not in (None, sha256):
        return None
    return {"name": archive.name, "size": archive.size, "md5": md5, "sha256": sha256}


# --- 2. unpack -----------------------------------------------------------------------------


def unpack(archive_path: Path, version: kr.Version, root: Path) -> dict:
    """Extract the archive's KuaiRand-<version>/ tree into root; returns what was left out."""
    final = root / version.directory
    stage = root / f".{version.directory}.partial"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    extracted, skipped = 0, []
    print(f"unpack    {archive_path.name} -> {final}", flush=True)
    with tarfile.open(archive_path, "r|gz") as tar:
        for member in tar:
            parts = Path(member.name).parts
            if not parts:
                continue  # "." itself
            if parts[0] != version.directory or parts[-1].startswith("._"):
                skipped.append(member.name)
                continue
            try:
                tar.extract(member, stage, filter="data")
            except tarfile.FilterError as e:
                raise SystemExit(f"{archive_path.name}: refused member {member.name!r}: {e}") from e
            extracted += 1
    tree = stage / version.directory
    if not tree.is_dir():
        raise SystemExit(
            f"{archive_path.name} has no {version.directory}/ directory; top-level entries: "
            f"{sorted({Path(n).parts[0] for n in skipped})[:10]}"
        )
    tree.rename(final)
    shutil.rmtree(stage)
    return {"members": extracted, "skipped": skipped[:50], "skipped_count": len(skipped)}


# --- 3. check ------------------------------------------------------------------------------


def count_lines(path: Path) -> int:
    n, last = 0, b"\n"
    with path.open("rb") as f:
        while block := f.read(8 * CHUNK):
            n += block.count(b"\n")
            last = block[-1:]
    return n + (last != b"\n")  # a last line without a newline


def first_row(path: Path) -> list[str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f), [])


def check_file(path: Path, expected: tuple[str, ...]) -> dict:
    """Size, header and rows of one CSV; `problems` lists what downstream code cannot live with.

    A later part of a split file (`_part2`, ...) may come without a header; its fields must
    then be as many as the columns. An unnamed first column (a written-out index) is allowed.
    """
    row = first_row(path)
    header = any(c in expected for c in row)
    info: dict = {"size": path.stat().st_size, "header": header}
    problems = []
    if header:
        info["columns"] = row
        missing = [c for c in expected if c not in row]
        extra = [c for c in row if c not in expected]
        if missing:
            problems.append(f"missing columns {missing}")
        if extra:
            info["extra_columns"] = extra
        if row[: len(expected)] != list(expected) and not missing:
            info["column_order"] = "differs from the README"
    else:
        if "_part" not in path.name or path.name.endswith("_part1.csv"):
            problems.append(f"no header (first row {row[:5]}...)")
        elif len(row) not in (len(expected), len(expected) + 1):
            problems.append(f"no header and {len(row)} fields, expected {len(expected)}")
    info["rows"] = count_lines(path) - (1 if header else 0)
    info["problems"] = problems
    return info


def check(version: kr.Version, directory: Path) -> dict:
    """Every CSV of the version against the README; see the module docstring."""
    t0 = time.monotonic()
    files, problems = {}, []
    for kind, rel in version.paths():
        path = directory / rel
        if not path.exists():
            problems.append(f"{rel}: missing")
            continue
        info = check_file(path, kr.COLUMNS[kind])
        info["kind"] = kind
        files[rel] = info
        problems += [f"{rel}: {p}" for p in info["problems"]]
        print(f"checked   {rel}: {info['rows']:,} rows, {info['size'] / 1e9:.2f} GB", flush=True)

    def rows(kind: str) -> int | None:
        rels = version.files[kind]
        if any(r not in files for r in rels):
            return None
        return sum(files[r]["rows"] for r in rels)

    counts = {}
    for name, kind, expected in (
        ("standard_rows", "standard_log", version.standard_rows),
        ("random_rows", "random_log", version.random_rows),
        ("users", "user_features", version.users),
    ):
        got = rows(kind)
        counts[name] = {"readme": expected, "files": got, "same": got == expected}
    listed = {rel for _, rel in version.paths()}
    others = sorted(
        str(p.relative_to(directory))
        for p in directory.rglob("*")
        if p.is_file() and str(p.relative_to(directory)) not in listed
    )
    return {
        "ok": not problems,
        "problems": problems,
        "counts": counts,
        "files": files,
        "other_files": others,
        "seconds": round(time.monotonic() - t0, 1),
    }


def unchanged(directory: Path, manifest: dict) -> bool:
    """The manifest checked out and every file it lists still has the size it recorded."""
    files = manifest.get("check", {}).get("files", {})
    if not manifest.get("check", {}).get("ok") or not files:
        return False
    for rel, info in files.items():
        p = directory / rel
        if not p.exists() or p.stat().st_size != info["size"]:
            return False
    return True


# --- 4. run --------------------------------------------------------------------------------


def run(
    version: kr.Version,
    root: Path,
    *,
    recheck: bool = False,
    delete_archive: bool = False,
    download_only: bool = False,
    opener: Callable = urllib.request.urlopen,
    sleep: Callable[[float], None] = time.sleep,
    quiet: bool = False,
) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / version.archive.name
    directory = root / version.directory
    manifest_path = root / f"{version.directory}.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest |= {
        "version": version.key,
        "record": kr.RECORD_URL,
        "readme_commit": kr.README_COMMIT,
    }

    if not directory.exists():
        archive = verify_archive(version.archive, archive_path) if archive_path.exists() else None
        if archive is None:
            if archive_path.exists():  # wrong size or checksum: set aside, download again
                archive_path.replace(archive_path.with_name(archive_path.name + ".bad"))
            have = archive_path.with_name(archive_path.name + ".part")
            have = have.stat().st_size if have.exists() else 0
            later = 0 if download_only else version.unpacked_bytes
            need_space(root, version.archive.size - have + later, f"KuaiRand-{version.key}")
            archive = fetch(version.archive, archive_path, opener, sleep, quiet)
        else:
            print(f"ok        {archive_path.name}: md5 {archive['md5']}")
        manifest["archive"] = archive | {"verified_at": _now(), "deleted": False}
        if download_only:
            _write(manifest_path, manifest)
            return manifest
        need_space(root, version.unpacked_bytes, f"unpacking {archive_path.name}")
        manifest["unpack"] = unpack(archive_path, version, root)
        recheck = True
    elif archive_path.exists() and not manifest.get("archive"):
        archive = verify_archive(version.archive, archive_path)  # unpacked by hand: check it too
        manifest["archive"] = (archive or {"name": version.archive.name, "matches": False}) | {
            "verified_at": _now(),
            "deleted": False,
        }

    if recheck or not unchanged(directory, manifest):
        manifest["check"] = check(version, directory)
        manifest["checked_at"] = _now()
    else:
        print(f"ok        {directory.name}: files unchanged since {manifest.get('checked_at')}")
    _write(manifest_path, manifest)
    result = manifest["check"]
    for name, c in result["counts"].items():
        got = "-" if c["files"] is None else f"{c['files']:,}"
        mark = "same as" if c["same"] else "DIFFERS from"
        print(f"count     {name}: {got}, {mark} the README's {c['readme']:,}")
    if not result["ok"]:
        raise SystemExit(
            f"{directory} does not match the README (details in {manifest_path}):\n  "
            + "\n  ".join(result["problems"])
        )
    if delete_archive and archive_path.exists():
        archive_path.unlink()
        manifest.setdefault("archive", {})["deleted"] = True
        _write(manifest_path, manifest)
        print(f"deleted   {archive_path.name} (its checksums stay in {manifest_path.name})")
    print(f"manifest  {manifest_path}")
    return manifest


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _write(path: Path, manifest: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--version", choices=list(kr.VERSIONS), default="1K")
    parser.add_argument(
        "--dir",
        type=Path,
        default=paths.KUAIRAND,
        help="where the archives and unpacked versions go (default: RECLOOP_KUAIRAND_DIR or "
        "data/raw/kuairand)",
    )
    parser.add_argument(
        "--check", action="store_true", help="re-read the unpacked files even if unchanged"
    )
    parser.add_argument(
        "--delete-archive",
        action="store_true",
        help="delete the .tar.gz once the unpacked files check out",
    )
    parser.add_argument(
        "--download-only", action="store_true", help="download and verify the archive only"
    )
    args = parser.parse_args(argv)
    run(
        kr.VERSIONS[args.version],
        args.dir,
        recheck=args.check,
        delete_archive=args.delete_archive,
        download_only=args.download_only,
    )


if __name__ == "__main__":
    sys.exit(main())
