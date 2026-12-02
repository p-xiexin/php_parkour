"""Raw metric-depth shared memory; no camera acquisition or preprocessing."""

import fcntl
import mmap
import os
from pathlib import Path
import struct
import time

import numpy as np


RAW_DEPTH_SHAPE = (60, 106)
SIM_DEPTH_SHM = "php_t2_depth"
ROBOT_DEPTH_SHM = "php_t2_robot_depth"
_MAGIC = b"PHPDEPTH"
_VERSION = 1
_HEADER = struct.Struct("<8sIIIIQd")
_SEQ_OFFSET = struct.calcsize("<8sIIII")
_STAMP_OFFSET = struct.calcsize("<8sIIIIQ")
_PAYLOAD_BYTES = int(np.prod(RAW_DEPTH_SHAPE)) * np.dtype(np.float32).itemsize
_TOTAL_BYTES = _HEADER.size + _PAYLOAD_BYTES


def _paths(name):
    if not name or name in (".", "..") or "/" in name or "\0" in name:
        raise ValueError("Depth shared-memory name must be a plain non-empty name")
    return Path("/dev/shm") / name, Path("/tmp") / f"{name}.writer.lock"


class DepthSharedMemoryWriter:
    """Single-writer seqlock for raw ``60 x 106`` metric depth frames."""

    def __init__(self, name):
        self.name = name
        self.path, lock_path = _paths(name)
        self._lock = lock_path.open("a+b")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise RuntimeError(f"Depth shared-memory writer already active: {name}") from None
        self._fd = self._map = self._frame = None
        try:
            # A crashed writer releases the flock but can leave its name behind.
            self.path.unlink(missing_ok=True)
            self._fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            stat = os.fstat(self._fd)
            self._identity = (stat.st_dev, stat.st_ino)
            os.ftruncate(self._fd, _TOTAL_BYTES)
            self._map = mmap.mmap(self._fd, _TOTAL_BYTES, access=mmap.ACCESS_WRITE)
            self._map[:_HEADER.size] = _HEADER.pack(
                _MAGIC, _VERSION, RAW_DEPTH_SHAPE[0], RAW_DEPTH_SHAPE[1], 0, 0, 0.0
            )
            self._frame = np.ndarray(
                RAW_DEPTH_SHAPE, dtype=np.float32, buffer=self._map, offset=_HEADER.size
            )
            self._frame.fill(np.nan)
            self.sequence = 0
        except BaseException:
            self.close()
            raise

    def publish(self, metric_depth, stamp=None):
        frame = np.asarray(metric_depth, dtype=np.float32)
        if frame.shape != RAW_DEPTH_SHAPE or not np.isfinite(frame).all():
            raise ValueError(f"Expected finite raw metric depth with shape {RAW_DEPTH_SHAPE}")
        stamp = time.monotonic() if stamp is None else float(stamp)
        if not np.isfinite(stamp) or stamp < 0:
            raise ValueError("Depth timestamp must be finite and non-negative")
        completed = self.sequence + 2
        struct.pack_into("<Q", self._map, _SEQ_OFFSET, completed - 1)
        np.copyto(self._frame, frame)
        struct.pack_into("<d", self._map, _STAMP_OFFSET, stamp)
        struct.pack_into("<Q", self._map, _SEQ_OFFSET, completed)
        self.sequence = completed

    def close(self):
        self._frame = None
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        try:
            stat = self.path.stat()
            if (stat.st_dev, stat.st_ino) == getattr(self, "_identity", None):
                self.path.unlink()
        except FileNotFoundError:
            pass
        if self._lock is not None:
            fcntl.flock(self._lock, fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None


class DepthSharedMemoryReader:
    """Attach lazily and copy only complete, newly published raw frames."""

    def __init__(self, name):
        self.name = name
        self.path, _ = _paths(name)
        self._fd = self._map = None
        self._identity = None
        self.frame = None
        self.stamp = 0.0
        self.sequence = 0
        self.receive_count = 0

    def _detach(self):
        if self._map is not None:
            self._map.close()
            self._map = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        self._identity = None

    def _attach(self):
        try:
            fd = os.open(self.path, os.O_RDONLY)
        except FileNotFoundError:
            return False
        try:
            stat = os.fstat(fd)
            if stat.st_size != _TOTAL_BYTES:
                raise ValueError(f"Invalid depth shared-memory size: {stat.st_size}")
            mapping = mmap.mmap(fd, _TOTAL_BYTES, access=mmap.ACCESS_READ)
            magic, version, height, width, _, _, _ = _HEADER.unpack_from(mapping)
            if (magic, version, height, width) != (_MAGIC, _VERSION, *RAW_DEPTH_SHAPE):
                mapping.close()
                raise ValueError("Invalid depth shared-memory header")
        except BaseException:
            os.close(fd)
            raise
        self._fd, self._map = fd, mapping
        self._identity = (stat.st_dev, stat.st_ino)
        self.sequence = 0
        return True

    def _mapping_is_current(self):
        if self._map is None:
            return False
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self._detach()
            return False
        if (stat.st_dev, stat.st_ino) != self._identity:
            self._detach()
            return False
        return True

    def poll(self, wait_ms=0):
        deadline = time.monotonic() + max(0, wait_ms) / 1000
        while True:
            if not self._mapping_is_current() and not self._attach():
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.002)
                continue
            first = struct.unpack_from("<Q", self._map, _SEQ_OFFSET)[0]
            if first and not first & 1:
                stamp = struct.unpack_from("<d", self._map, _STAMP_OFFSET)[0]
                frame = np.frombuffer(
                    self._map, dtype=np.float32, count=np.prod(RAW_DEPTH_SHAPE), offset=_HEADER.size
                ).reshape(RAW_DEPTH_SHAPE).copy()
                second = struct.unpack_from("<Q", self._map, _SEQ_OFFSET)[0]
                if first == second and not second & 1:
                    if second != self.sequence:
                        if not np.isfinite(frame).all() or not np.isfinite(stamp):
                            raise ValueError("Non-finite raw depth shared-memory frame")
                        self.frame, self.stamp, self.sequence = frame, stamp, second
                        self.receive_count += 1
                        return True
                    return False
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.001)

    def close(self):
        self._detach()
