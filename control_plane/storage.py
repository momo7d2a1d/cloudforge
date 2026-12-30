# -*- coding: utf-8 -*-
"""云炼 CloudForge —— 对象存储抽象层（MinIO / 本地目录两种后端）

桶布局（对应报告「数据及存储」）：
  datasets/     用户上传的训练数据集（jsonl）
  models/       基座模型登记信息
  checkpoints/  训练检查点（断点续训数据源，滚动保留最近 K 个）
  artifacts/    训练产出的 LoRA 适配器包
"""
import io
import os
from pathlib import Path

from . import config


class StorageError(Exception):
    pass


class LocalStorage:
    def __init__(self, root: Path):
        self.root = Path(root)
        for b in config.BUCKETS:
            (self.root / b).mkdir(parents=True, exist_ok=True)

    def _p(self, bucket: str, key: str) -> Path:
        if bucket not in config.BUCKETS:
            raise StorageError(f"unknown bucket {bucket}")
        key = key.replace("\\", "/").lstrip("/")
        if ".." in key.split("/"):
            raise StorageError("invalid key")
        p = self.root / bucket / key
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def put_bytes(self, bucket: str, key: str, data: bytes) -> None:
        p = self._p(bucket, key)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)

    def get_bytes(self, bucket: str, key: str) -> bytes:
        p = self._p(bucket, key)
        if not p.exists():
            raise FileNotFoundError(f"{bucket}/{key}")
        return p.read_bytes()

    def exists(self, bucket: str, key: str) -> bool:
        return self._p(bucket, key).exists()

    def delete(self, bucket: str, key: str) -> None:
        p = self._p(bucket, key)
        if p.exists():
            p.unlink()

    def list_keys(self, bucket: str, prefix: str = "") -> list:
        base = self.root / bucket
        out = []
        if not base.exists():
            return out
        for dirpath, _dirs, files in os.walk(base):
            for f in files:
                fp = Path(dirpath) / f
                key = str(fp.relative_to(base)).replace("\\", "/")
                if key.startswith(prefix):
                    out.append((key, fp.stat().st_size))
        out.sort()
        return out


class MinioStorage:
    def __init__(self):
        from minio import Minio  # 延迟导入：本地后端无需安装 minio 包

        self.client = Minio(
            config.MINIO_ENDPOINT,
            access_key=config.MINIO_ACCESS_KEY,
            secret_key=config.MINIO_SECRET_KEY,
            secure=config.MINIO_SECURE,
        )
        for b in config.BUCKETS:
            if not self.client.bucket_exists(b):
                self.client.make_bucket(b)

    def put_bytes(self, bucket: str, key: str, data: bytes) -> None:
        self.client.put_object(bucket, key, io.BytesIO(data), length=len(data))

    def get_bytes(self, bucket: str, key: str) -> bytes:
        resp = self.client.get_object(bucket, key)
        try:
            return resp.read()
        finally:
            resp.close()
            resp.release_conn()

    def exists(self, bucket: str, key: str) -> bool:
        try:
            self.client.stat_object(bucket, key)
            return True
        except Exception:
            return False

    def delete(self, bucket: str, key: str) -> None:
        try:
            self.client.remove_object(bucket, key)
        except Exception:
            pass

    def list_keys(self, bucket: str, prefix: str = "") -> list:
        out = []
        for obj in self.client.list_objects(bucket, prefix=prefix, recursive=True):
            out.append((obj.object_name, obj.size or 0))
        out.sort()
        return out


_singleton = None


def get_storage():
    global _singleton
    if _singleton is None:
        if config.STORAGE_BACKEND == "minio":
            _singleton = MinioStorage()
        else:
            _singleton = LocalStorage(config.STORAGE_LOCAL_DIR)
    return _singleton
