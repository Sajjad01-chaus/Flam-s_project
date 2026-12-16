"""Offline regression checks for evidence verification and replay isolation."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from urllib.response import addinfourl
from unittest.mock import patch

import reproduce


class ReplayTests(unittest.TestCase):
    def test_saved_evidence_accepts_line_endings_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, manifest = root / "table.csv", root / "index"
            expected = hashlib.sha256(b"1,2\n").hexdigest()
            manifest.write_text(f"{expected}  table.csv\n", encoding="utf-8")
            path.write_bytes(b"1,2\r\n")
            self.assertEqual(reproduce.verify_manifest(root, manifest, text=True), 1)
            with self.assertRaisesRegex(ValueError, "Checksum"):
                reproduce.verify_manifest(root, manifest)
            path.write_bytes(b"1,3\n")
            with self.assertRaisesRegex(ValueError, "table.csv"):
                reproduce.verify_manifest(root, manifest, text=True)

    def test_reject_bad_download_and_preserve_existing_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source, dest = Path(tmp) / "source", Path(tmp) / "cache"
            source.write_bytes(b"original")
            digest = reproduce.digest(source)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                reproduce.asset(dest, source.as_uri(), "0" * 64)
            self.assertFalse(dest.exists())
            reproduce.asset(dest, source.as_uri(), digest)
            with patch.object(reproduce, "urlopen", side_effect=AssertionError("Cache hit used network")):
                reproduce.asset(dest, source.as_uri(), digest)
                with self.assertRaisesRegex(ValueError, "Checksum"):
                    reproduce.asset(dest, source.as_uri(), "0" * 64)
            self.assertEqual(dest.read_bytes(), b"original")

    def test_changed_replay_never_replaces_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            saved, fresh = Path(tmp) / "saved", Path(tmp) / "fresh"
            saved.write_bytes(b"old")
            fresh.write_bytes(b"new")
            with self.assertRaisesRegex(ValueError, "differs"):
                reproduce.require_match(fresh, saved)
            self.assertEqual(saved.read_bytes(), b"old")
            self.assertEqual(fresh.read_bytes(), b"new")

    def test_interrupted_download_resumes_at_verified_offset(self) -> None:
        first = addinfourl(io.BytesIO(b"ab"), {"Content-Length": "4"}, "https://example.org", 200)
        rest = addinfourl(io.BytesIO(b"cd"), {"Content-Range": "bytes 2-3/4"}, "https://example.org", 206)
        with (tempfile.TemporaryDirectory() as tmp, patch.object(reproduce.time, "sleep"),
              patch.object(reproduce, "urlopen", side_effect=[first, rest]) as fetch,
              self.assertLogs(level="WARNING")):
            dest = Path(tmp) / "model"
            reproduce.asset(dest, "https://example.org", hashlib.sha256(b"abcd").hexdigest())
            self.assertEqual(fetch.call_args.args[0].get_header("Range"), "bytes=2-")
            self.assertEqual(dest.read_bytes(), b"abcd")

    def test_quick_skips_installation_downloads_and_generation(self) -> None:
        with (self.assertLogs(level="INFO"),
              patch.object(reproduce.sys, "argv", ["reproduce.py", "--quick"]),
              patch.object(reproduce, "offline") as offline,
              patch.object(reproduce, "rebuild", side_effect=AssertionError),
              patch.object(reproduce, "regenerate_pilot", side_effect=AssertionError)):
            self.assertEqual(reproduce.main(), 0)
            offline.assert_called_once_with(None)


if __name__ == "__main__":
    unittest.main()
