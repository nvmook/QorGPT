"""Portable work-directory archives used to resume training across providers."""
from pathlib import Path, PurePosixPath
import tarfile
import sys


def pack_work(work_dir, archive_path):
    """Create a portable archive containing the whole QORGPT_WORK directory."""
    work_dir = Path(work_dir).resolve()
    archive_path = Path(archive_path)
    if not work_dir.is_dir():
        raise FileNotFoundError(f"work directory does not exist: {work_dir}")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(work_dir, arcname=work_dir.name,
                filter=lambda info: None if any(x in info.name.split("/") for x in
                    ("__pycache__", ".pytest_cache")) or info.name.endswith((".tmp", ".pyc")) else info)
    return archive_path


def safe_extract_work(archive_path, destination):
    """Extract a trusted workflow archive while rejecting path traversal."""
    archive_path, destination = Path(archive_path), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            name = PurePosixPath(member.name)
            if name.is_absolute() or ".." in name.parts:
                raise RuntimeError(f"unsafe path in resume archive: {member.name}")
            target = (destination / Path(*name.parts)).resolve()
            if destination != target and destination not in target.parents:
                raise RuntimeError(f"unsafe path in resume archive: {member.name}")
            if member.issym() or member.islnk() or member.isdev():
                raise RuntimeError(f"unsupported archive entry: {member.name}")
        if sys.version_info >= (3, 12):
            tar.extractall(destination, members=members, filter="data")
        else:  # Python 3.11 on GitHub Actions has no extraction filter argument.
            tar.extractall(destination, members=members)
    return destination
