from __future__ import annotations
import time, struct
import contextlib
import rocksdbpy
from rocksdbpy import Option, WriteBatch, open as open_db, open_default, open_with_ttl

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def now_ms() -> int:
    return int(time.time() * 1000)

# eviction thresholds (ms)
N_HOT  = 4_000
N_WARM = 60_000

# -----------------------------------------------------------------------------
# Low-level DB wrapper with context manager (rocksdbpy)
# -----------------------------------------------------------------------------
class StorageDB(contextlib.AbstractContextManager):
    """
    Wraps a rocksdbpy handle, ensuring .close() on exit.
    Exposes .put(k,v), .get(k), .delete(k), and .write(batch).
    """
    def __init__(self, path: str,
                 ttl: int | None = None,
                 opts: Option | None = None):
        # build options if not provided
        if opts is None:
            opts = Option()
            opts.create_if_missing(True)

        # open based on ttl or default
        if ttl is not None:
            self._db = open_with_ttl(path, ttl, opts)
        else:
            # prefer explicit open, fallback to default
            try:
                self._db = open_db(path, opts)
            except AttributeError:
                self._db = open_default(path)

    def put(self, key: bytes, val: bytes):
        batch = WriteBatch()
        batch.add(key, val)
        self._db.write(batch)

    def get(self, key: bytes) -> bytes | None:
        return self._db.get(key)

    def delete(self, key: bytes):
        self._db.delete(key)

    def write(self, batch: WriteBatch):
        self._db.write(batch)

    def close(self):
        try:
            self._db.close()
        except Exception:
            pass  # some builds no-op

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

# -----------------------------------------------------------------------------
# PageCache: three-tier with context manager
# -----------------------------------------------------------------------------
class PageCache(contextlib.AbstractContextManager):
    """
    Tiered cache: GPU dict → RAM dict → StorageDB (SSD).
    On __exit__, closes the underlying DB.
    """
    def __init__(self, ssd_path: str,
                 gpu_cap: int = 600_000,
                 ram_cap: int = 2_000_000,
                 ttl: int | None = None):
        # open SSD tier
        self._dbwrapper = StorageDB(ssd_path, ttl=ttl)
        print(f"[PageCache] rocksdbpy SSD open at {ssd_path}")

        self.gpu      = {i: (b'', now_ms()) for i in range(64)}
        self.ram      = {}
        self.gpu_cap  = gpu_cap
        self.ram_cap  = ram_cap

    def touch_gpu(self, eid: int, blob: bytes | None = None):
        prev = self.gpu.get(eid, (b'', 0))[0]
        self.gpu[eid] = (blob if blob is not None else prev, now_ms())

    def fetch(self, eid: int) -> bytes | None:
        """Get payload from GPU→RAM→SSD."""
        if eid in self.gpu:
            self.touch_gpu(eid)
            return self.gpu[eid][0]

        if eid in self.ram:
            blob, _ = self.ram.pop(eid)
            self.touch_gpu(eid, blob)
            return blob

        key = eid.to_bytes(8, 'little')
        blob = self._dbwrapper.get(key)
        if blob is not None:
            self.touch_gpu(eid, blob)
        return blob

    def put(self, eid: int, blob: bytes):
        """Write into GPU & RAM & SSD."""
        self.touch_gpu(eid, blob)
        self.ram[eid] = (blob, now_ms())
        key = eid.to_bytes(8, 'little')
        self._dbwrapper.put(key, blob)

    pack   = staticmethod(lambda i1,i2,w: struct.pack('<IIe', i1,i2,w))
    unpack = staticmethod(lambda blob: struct.unpack('<IIe', blob))

    def evict(self, hot: int = N_HOT, warm: int = N_WARM):
        """Demote stale GPU→RAM and RAM→SSD entries."""
        now = now_ms()
        # GPU → RAM
        for eid,(blob,t) in list(self.gpu.items()):
            if now - t > hot or len(self.gpu) > self.gpu_cap:
                self.ram[eid] = (blob, t)
                self.gpu.pop(eid, None)
        # RAM → SSD
        for eid,(blob,t) in list(self.ram.items()):
            if now - t > warm or len(self.ram) > self.ram_cap:
                key = eid.to_bytes(8, 'little')
                self._dbwrapper.put(key, blob)
                self.ram.pop(eid, None)

    def close(self):
        """Explicit close (also on context exit)."""
        self._dbwrapper.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
