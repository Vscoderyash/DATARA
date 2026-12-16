import sqlite3
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from api.collection import fetch_bytes
from api.knowledge import _dedupe_records


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self, size):
        return self.payload[:size]


class BoundedFetchTests(unittest.TestCase):
    @patch("api.collection.time.sleep")
    @patch("api.collection.urlopen")
    def test_retries_transient_network_failure_once(self, urlopen, sleep):
        urlopen.side_effect = [URLError("temporary"), FakeResponse(b"ok")]
        self.assertEqual(fetch_bytes("https://example.test/feed", max_bytes=10), b"ok")
        self.assertEqual(urlopen.call_count, 2)
        sleep.assert_called_once()

    @patch("api.collection.time.sleep")
    @patch("api.collection.urlopen")
    def test_does_not_retry_permanent_http_error(self, urlopen, sleep):
        urlopen.side_effect = HTTPError("https://example.test/feed", 404, "missing", {}, None)
        with self.assertRaises(HTTPError):
            fetch_bytes("https://example.test/feed", max_bytes=10)
        urlopen.assert_called_once()
        sleep.assert_not_called()

    @patch("api.collection.time.sleep")
    @patch("api.collection.urlopen")
    def test_retries_are_capped_and_response_size_is_enforced(self, urlopen, sleep):
        urlopen.side_effect = URLError("temporary")
        with self.assertRaises(URLError):
            fetch_bytes("https://example.test/feed", attempts=20)
        self.assertEqual(urlopen.call_count, 3)

        urlopen.reset_mock()
        urlopen.side_effect = None
        urlopen.return_value = FakeResponse(b"oversized")
        with self.assertRaisesRegex(ValueError, "size limit"):
            fetch_bytes("https://example.test/feed", max_bytes=4)
        urlopen.assert_called_once()


class SharedRecordDedupeTests(unittest.TestCase):
    def test_skips_stored_and_in_batch_id_or_content_duplicates(self):
        connection = sqlite3.connect(":memory:")
        connection.execute("CREATE TABLE records(id TEXT PRIMARY KEY, content_hash TEXT)")
        connection.execute("INSERT INTO records VALUES('stored-id','stored-hash')")
        items = [
            {"id": "stored-id", "content_hash": "stored-hash"},
            {"id": "new-id", "content_hash": "stored-hash"},
            {"id": "kept-id", "content_hash": "new-hash"},
            {"id": "kept-id", "content_hash": "different-hash"},
            {"id": "other-id", "content_hash": "new-hash"},
            {"id": "missing-hash"},
        ]

        kept, added = _dedupe_records(connection, items)

        self.assertEqual([item["id"] for item in kept], ["kept-id", "missing-hash"])
        self.assertEqual(added, 2)
        connection.close()


if __name__ == "__main__":
    unittest.main()
