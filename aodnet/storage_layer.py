from __future__ import annotations

import contextlib
from pathlib import Path
import sqlite3
import struct

try:
    import rocksdbpy
    from rocksdbpy import Option, WriteBatch, open as open_db, open_default, open_with_ttl
except ImportError:  # pragma: no cover - stdlib sqlite3 persistence fallback
    rocksdbpy = None
    Option = WriteBatch = open_db = open_default = open_with_ttl = None

from .packed import pack_ratio, unpack_ratio

# Integer cut eviction thresholds (AOD cut-indexed retention; zero wall-clock `time.time()`)
N_HOT = 4_000
N_WARM = 60_000


class StorageDB(contextlib.AbstractContextManager):
    """
    Wraps a rocksdbpy handle when installed, or falls back to stdlib sqlite3
    key-value persistence on disk when rocksdbpy is absent.
    Exposes .put(k, v), .get(k), .delete(k), and .close().
    """

    def __init__(self, path: str, ttl: int | None = None, opts=None):
        self._sqlite: sqlite3.Connection | None = None
        self._db = None
        if rocksdbpy is not None:
            if opts is None:
                opts = Option()
                opts.create_if_missing(True)
            if ttl is not None:
                self._db = open_with_ttl(path, ttl, opts)
            else:
                try:
                    self._db = open_db(path, opts)
                except AttributeError:
                    self._db = open_default(path)
        else:
            db_dir = Path(path)
            db_dir.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(db_dir / "edges.sqlite3"))
            conn.execute("CREATE TABLE IF NOT EXISTS kv (k BLOB PRIMARY KEY, v BLOB NOT NULL)")
            conn.commit()
            self._sqlite = conn

    def put(self, key: bytes, val: bytes):
        if self._sqlite is not None:
            self._sqlite.execute(
                "INSERT INTO kv (k, v) VALUES (?, ?) ON CONFLICT(k) DO UPDATE SET v = excluded.v",
                (sqlite3.Binary(key), sqlite3.Binary(val)),
            )
            self._sqlite.commit()
            return
        batch = WriteBatch()
        batch.add(key, val)
        self._db.write(batch)

    def get(self, key: bytes) -> bytes | None:
        if self._sqlite is not None:
            row = self._sqlite.execute("SELECT v FROM kv WHERE k = ?", (sqlite3.Binary(key),)).fetchone()
            return bytes(row[0]) if row is not None else None
        return self._db.get(key)

    def delete(self, key: bytes):
        if self._sqlite is not None:
            self._sqlite.execute("DELETE FROM kv WHERE k = ?", (sqlite3.Binary(key),))
            self._sqlite.commit()
            return
        self._db.delete(key)

    def write(self, batch):
        if self._db is not None:
            self._db.write(batch)

    def close(self):
        if self._sqlite is not None:
            try:
                self._sqlite.close()
            finally:
                self._sqlite = None
            return
        if self._db is not None:
            try:
                self._db.close()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class PageCache(contextlib.AbstractContextManager):
    """
    Three-tier cut-indexed cache: GPU dict -> RAM dict -> StorageDB (SSD).
    Uses monotonic integer cuts rather than wall-clock timestamps.
    """

    def __init__(
        self,
        ssd_path: str,
        gpu_cap: int = 600_000,
        ram_cap: int = 2_000_000,
        ttl: int | None = None,
    ):
        self._dbwrapper = StorageDB(ssd_path, ttl=ttl)
        backend_name = "rocksdbpy" if rocksdbpy is not None else "sqlite3"
        print(f"[PageCache] {backend_name} SSD open at {ssd_path}")

        self._cut = 0
        self.gpu = {i: (b"", 0) for i in range(64)}
        self.ram = {}
        self.gpu_cap = gpu_cap
        self.ram_cap = ram_cap

    def _next_cut(self) -> int:
        self._cut += 1
        return self._cut

    def touch_gpu(self, eid: int, blob: bytes | None = None):
        prev = self.gpu.get(eid, (b"", 0))[0]
        self.gpu[eid] = (blob if blob is not None else prev, self._next_cut())

    def fetch(self, eid: int) -> bytes | None:
        """Get payload from GPU->RAM->SSD."""
        if eid in self.gpu:
            self.touch_gpu(eid)
            return self.gpu[eid][0]

        if eid in self.ram:
            blob, _ = self.ram.pop(eid)
            self.touch_gpu(eid, blob)
            return blob

        key = eid.to_bytes(8, "little")
        blob = self._dbwrapper.get(key)
        if blob is not None:
            self.touch_gpu(eid, blob)
        return blob

    def put(self, eid: int, blob: bytes):
        """Write into GPU & RAM & SSD."""
        self.touch_gpu(eid, blob)
        self.ram[eid] = (blob, self._cut)
        key = eid.to_bytes(8, "little")
        self._dbwrapper.put(key, blob)

    @staticmethod
    def pack(i1, i2, w):
        return struct.pack("<II", i1, i2) + b"R1" + pack_ratio(w)

    @staticmethod
    def unpack(blob):
        if len(blob) == 10:
            return struct.unpack("<IIe", blob)
        if len(blob) < 11 or blob[8:10] != b"R1":
            raise ValueError("unknown edge record")
        i1, i2 = struct.unpack_from("<II", blob)
        return i1, i2, unpack_ratio(blob[10:])

    def evict(self, hot: int = N_HOT, warm: int = N_WARM):
        """Demote stale GPU->RAM and RAM->SSD entries by integer cut age."""
        cut = self._next_cut()
        for eid, (blob, c_i) in list(self.gpu.items()):
            if cut - c_i > hot or len(self.gpu) > self.gpu_cap:
                self.ram[eid] = (blob, c_i)
                self.gpu.pop(eid, None)
        for eid, (blob, c_i) in list(self.ram.items()):
            if cut - c_i > warm or len(self.ram) > self.ram_cap:
                key = eid.to_bytes(8, "little")
                self._dbwrapper.put(key, blob)
                self.ram.pop(eid, None)

    def close(self):
        self._dbwrapper.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
