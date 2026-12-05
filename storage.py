"""Private bounded session storage and opt-in FIFO final image archive."""
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from threading import RLock

ID = re.compile(r"^[a-f0-9]{32}$")
FILES = frozenset(("person1.png", "person2.png", "background.png", "composite.png", "harmonized.png"))


class Storage:
    def __init__(self, root, archive, ttl=3600, archive_limit=500 * 1024**2,
                 session_limit=32, temp_limit=512 * 1024**2):
        self.root = Path(root).resolve()
        self.archive = Path(archive).resolve()
        if self.root == self.archive or self.root in self.archive.parents or self.archive in self.root.parents:
            raise ValueError("Session and archive directories must be separate")
        self.ttl = max(1, ttl)
        self.archive_limit = max(0, archive_limit)
        self.session_limit = max(1, session_limit)
        self.temp_limit = max(1, temp_limit)
        self.lock = RLock()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.archive.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.sweep()
        with self.lock:
            self._prune_archive()

    def _dirs(self):
        return [p for p in self.root.iterdir() if ID.fullmatch(p.name) and p.is_dir() and not p.is_symlink()]

    def sweep(self):
        with self.lock:
            now = time.time()
            for p in self._dirs():
                if now - p.stat().st_mtime >= self.ttl:
                    shutil.rmtree(p)
            # Remove abandoned atomic-write temporary files from the archive.
            for p in self.archive.glob(".*.tmp"):
                if p.is_file() and now - p.stat().st_mtime >= self.ttl:
                    p.unlink(missing_ok=True)

    def create(self):
        with self.lock:
            self.sweep()
            if len(self._dirs()) >= self.session_limit:
                raise OverflowError("Too many active sessions. Try again later.")
            sid = uuid.uuid4().hex
            (self.root / sid).mkdir(mode=0o700)
            return sid

    def directory(self, sid):
        if not isinstance(sid, str) or not ID.fullmatch(sid):
            raise FileNotFoundError("Session not found")
        p = self.root / sid
        if not p.is_dir() or p.is_symlink() or time.time() - p.stat().st_mtime >= self.ttl:
            raise FileNotFoundError("Session expired or not found")
        os.utime(p, None)
        return p

    def path(self, sid, name):
        if name not in FILES:
            raise FileNotFoundError("Image not found")
        return self.directory(sid) / name

    def delete(self, sid):
        with self.lock:
            if isinstance(sid, str) and ID.fullmatch(sid):
                p = self.root / sid
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)

    def _temp_size(self):
        return sum(f.stat().st_size for p in self._dirs() for f in p.iterdir() if f.is_file())

    def save(self, sid, name, image):
        with self.lock:
            target = self.path(sid, name)
            tmp = target.with_suffix(".tmp")
            try:
                image.save(tmp, format="PNG")
                # Temporary write is included in the total; subtract overwritten target.
                old = target.stat().st_size if target.exists() else 0
                if self._temp_size() - old > self.temp_limit:
                    raise OverflowError("Temporary storage is full. Try again later.")
                os.replace(tmp, target)
                os.utime(target.parent, None)
            finally:
                tmp.unlink(missing_ok=True)
            return target

    def _archive_files(self):
        return sorted(
            (p for p in self.archive.glob("*.png") if p.is_file() and not p.is_symlink()),
            key=lambda p: (p.stat().st_mtime_ns, p.name),
        )

    def _prune_archive(self, incoming=0):
        files = self._archive_files()
        total = sum(p.stat().st_size for p in files)
        for p in files:
            if total + incoming <= self.archive_limit:
                break
            size = p.stat().st_size
            p.unlink()
            total -= size

    def retain(self, sid):
        """Copy only the final image; keep archive private and enforce byte quota."""
        with self.lock:
            src = self.path(sid, "harmonized.png")
            size = src.stat().st_size
            if not self.archive_limit or size > self.archive_limit:
                return False
            # Unique names avoid overwriting earlier opted-in compositions.
            dest = self.archive / (uuid.uuid4().hex + ".png")
            tmp = self.archive / ("." + dest.stem + ".tmp")
            try:
                self._prune_archive(size)
                shutil.copyfile(src, tmp)
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
            return True
