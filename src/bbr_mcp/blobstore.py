"""Original documents: the master copy. The search index can always be rebuilt from here."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

from .config import Settings

KEY_PATTERN = re.compile(r"^[A-Za-z0-9._/-]+$")


def _check_key(key: str) -> str:
    if not KEY_PATTERN.match(key) or ".." in key or key.startswith("/"):
        raise ValueError("Invalid storage key")
    return key


class BlobStore(Protocol):
    def put(self, key: str, data: bytes) -> None: ...
    def get(self, key: str) -> bytes: ...
    def delete(self, key: str) -> None: ...


class LocalBlobStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        return self.root / _check_key(key)

    def put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)


class S3BlobStore:
    """Any S3-compatible bucket: AWS S3, Huawei OBS, or Swiss/EU providers."""

    def __init__(self, settings: Settings):
        import boto3  # optional dependency: pip install .[s3]

        if not settings.s3_bucket:
            raise RuntimeError("BBR_BLOB_BACKEND=s3 needs BBR_S3_BUCKET")
        self.bucket = settings.s3_bucket
        self.prefix = settings.s3_prefix
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url or None,
            region_name=settings.s3_region or None,
        )

    def put(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=self.prefix + _check_key(key), Body=data)

    def get(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=self.prefix + _check_key(key))["Body"].read()

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self.prefix + _check_key(key))


class NoBlobStore:
    """Keeps no copy: the files stay only in your own folders (the document manager's default).
    A full rebuild then reads them from those folders again."""

    def put(self, key: str, data: bytes) -> None:
        return None

    def get(self, key: str) -> bytes:
        raise FileNotFoundError("Originals are not kept (BBR_BLOB_BACKEND=none); read the source folder")

    def delete(self, key: str) -> None:
        return None


def make_blobstore(settings: Settings) -> BlobStore:
    if settings.blob_backend == "none":
        return NoBlobStore()
    if settings.blob_backend == "local":
        return LocalBlobStore(settings.data_dir / "originals")
    if settings.blob_backend == "s3":
        return S3BlobStore(settings)
    raise RuntimeError(f"Unknown BBR_BLOB_BACKEND: {settings.blob_backend}")
