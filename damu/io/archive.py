"""Safe extraction of uploaded archives (DICOM folders arrive as .zip)."""
from __future__ import annotations

import shutil
import stat
import zipfile
from pathlib import Path


class ArchiveError(ValueError):
    pass


def safe_extract_zip(src: str | Path, dest: str | Path, *, max_files: int = 5000,
                     max_total_bytes: int = 4 * 1024**3, max_ratio: float = 200.0) -> int:
    """Extract ``src`` into ``dest`` refusing path traversal, absolute paths, links, zip bombs.

    Sizes are enforced on the bytes actually written, not on the (forgeable) header values.
    Returns the number of files extracted.
    """
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    try:
        zf = zipfile.ZipFile(src)
    except zipfile.BadZipFile as e:
        raise ArchiveError(f"not a valid zip archive: {e}") from e
    written = 0
    count = 0
    with zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if len(members) > max_files:
            raise ArchiveError(f"archive has {len(members)} files (limit {max_files})")
        compressed = sum(m.compress_size for m in members) or 1
        for m in members:
            name = m.filename.replace("\\", "/")
            if name.startswith("/") or ":" in name.split("/")[0] or ".." in Path(name).parts:
                raise ArchiveError(f"unsafe path in archive: {m.filename!r}")
            mode = (m.external_attr >> 16) & 0o170000
            if mode and stat.S_ISLNK(mode):
                raise ArchiveError(f"symbolic link in archive: {m.filename!r}")
            if name.startswith("__MACOSX/") or Path(name).name.startswith("._"):
                continue
            target = (dest / name).resolve()
            if dest not in target.parents:
                raise ArchiveError(f"unsafe path in archive: {m.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as fsrc, open(target, "wb") as fdst:
                while chunk := fsrc.read(1 << 20):
                    written += len(chunk)
                    if written > max_total_bytes:
                        raise ArchiveError(f"archive expands beyond {max_total_bytes // 1024**2} MB")
                    if written > max_ratio * compressed and written > 50 * 1024**2:
                        raise ArchiveError("suspicious compression ratio (possible zip bomb)")
                    fdst.write(chunk)
            count += 1
    if count == 0:
        raise ArchiveError("archive contains no files")
    return count


def ingest_upload(path: str | Path, dest: str | Path, **limits) -> Path:
    """Accept a .zip (extracted safely) or an existing directory of DICOM files; return the folder."""
    path, dest = Path(path), Path(dest)
    if path.is_dir():
        return path
    if zipfile.is_zipfile(path):
        safe_extract_zip(path, dest, **limits)
        return dest
    dest.mkdir(parents=True, exist_ok=True)  # a single DICOM file is not a series, but keep the error downstream
    shutil.copy2(path, dest / path.name)
    return dest
