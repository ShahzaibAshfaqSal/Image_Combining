import os
import tempfile
import time
import unittest
from pathlib import Path
from PIL import Image
from storage import Storage

class StorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.store = Storage(root / "sessions", root / "archive", ttl=60)
        self.image = Image.new("RGBA", (20, 20), "red")

    def test_expiration_and_archive_independence(self):
        sid = self.store.create()
        self.store.save(sid, "harmonized.png", self.image)
        self.assertTrue(self.store.retain(sid))
        old = time.time() - 120
        os.utime(self.store.root / sid, (old, old))
        self.store.sweep()
        self.assertFalse((self.store.root / sid).exists())
        self.assertEqual(len(list(self.store.archive.glob("*.png"))), 1)

    def test_fifo(self):
        sid = self.store.create()
        path = self.store.save(sid, "harmonized.png", self.image)
        self.store.archive_limit = path.stat().st_size
        self.assertTrue(self.store.retain(sid))
        first = next(self.store.archive.glob("*.png"))
        self.assertTrue(self.store.retain(sid))
        self.assertFalse(first.exists())
        self.assertEqual(len(list(self.store.archive.glob("*.png"))), 1)

    def test_invalid_session_and_filename(self):
        with self.assertRaises(FileNotFoundError):
            self.store.path("../archive", "harmonized.png")
        sid = self.store.create()
        with self.assertRaises(FileNotFoundError):
            self.store.path(sid, "../secret")

    def test_temp_limit(self):
        sid = self.store.create()
        self.store.temp_limit = 1
        with self.assertRaises(OverflowError):
            self.store.save(sid, "person1.png", self.image)
        self.assertEqual(list((self.store.root / sid).iterdir()), [])

    def test_session_limit(self):
        self.store.session_limit = 1
        self.store.create()
        with self.assertRaises(OverflowError):
            self.store.create()

if __name__ == "__main__":
    unittest.main()
