"""Small helpers for recording reproducible experiment inputs and artifacts."""

import hashlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def sha256_file(path: Path) -> str:
    """Return a streaming SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_values(values) -> str:
    """Hash a stable, line-delimited sequence of row identifiers."""
    payload = "\n".join(str(value) for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def package_version(distribution: str) -> str | None:
    """Return an installed distribution version, or None when not installed."""
    try:
        return version(distribution)
    except PackageNotFoundError:
        return None
