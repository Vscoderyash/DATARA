import unittest
from unittest.mock import patch

from api.index import app as shared_app, persist_records
from api.personal import app as personal_app, count_new_records


class DocumentationRouteTests(unittest.TestCase):
    def test_shared_api_docs_are_mounted_under_api_prefix(self):
        paths = {getattr(route, "path", None) for route in shared_app.routes}
        self.assertIn("/api/docs", paths)
        self.assertIn("/api/openapi.json", paths)
        self.assertIn("/api/redoc", paths)

    def test_personal_api_docs_are_mounted_under_personal_prefix(self):
        paths = {getattr(route, "path", None) for route in personal_app.routes}
        self.assertIn("/api/personal/docs", paths)
        self.assertIn("/api/personal/openapi.json", paths)
        self.assertIn("/api/personal/redoc", paths)


class PersistenceNoOpTests(unittest.TestCase):
    @patch("api.index.turso_configured", return_value=True)
    @patch("api.index.turso_connect")
    def test_empty_batch_is_successful_noop_with_database(self, connect, configured):
        self.assertTrue(persist_records([]))
        connect.assert_not_called()

    @patch("api.index.turso_configured", return_value=False)
    def test_empty_batch_is_not_reported_persisted_without_database(self, configured):
        self.assertFalse(persist_records([]))


class PersonalCollectionCountTests(unittest.TestCase):
    def test_counts_new_ids_not_total_source_record_count(self):
        # A feed returns only its latest 30 items while the index may hold
        # hundreds of older records from that same source.
        existing = {f"old-{index}" for index in range(120)}
        items = [
            {"id": "old-1"},
            {"id": "new-1"},
            {"id": "new-2"},
            {"id": "new-1"},
            {"title": "missing ID"},
        ]
        self.assertEqual(count_new_records(existing, items), 2)

    def test_empty_batch_has_no_new_records(self):
        self.assertEqual(count_new_records({"already-stored"}, []), 0)


if __name__ == "__main__":
    unittest.main()
