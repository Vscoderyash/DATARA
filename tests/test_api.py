import unittest
import os
import sqlite3
from fastapi import HTTPException
from fastapi.testclient import TestClient
from starlette.requests import Request
from unittest.mock import patch

from api.index import app as shared_app, persist_records, scheduled_collect, ensure_turso_schema, model_corpus
from api.personal import app as personal_app, count_new_records, collect_for_user
from api.knowledge import _extractive_brain_answer, _model_draft_is_grounded, _model_draft_is_substantive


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


class ModelListingTests(unittest.TestCase):
    def test_split_model_checkpoints_are_listed_with_parameter_counts(self):
        response = TestClient(shared_app).get("/v1/models")
        self.assertEqual(response.status_code, 200)
        models = {item["id"]: item for item in response.json()["data"]}
        self.assertEqual(models["datara-100k"]["parameter_count"], 101_282)
        self.assertEqual(models["datara-500k"]["parameter_count"], 500_082)
        self.assertEqual(models["datara-1m"]["parameter_count"], 1_000_130)
        self.assertEqual(models["datara-coder-1m"]["parameter_count"], 1_000_000)
        self.assertEqual(models["datara-coder-1m"]["architecture"], "decoder_lm")

    @patch("api.personal.user_from_header", return_value="usr_coder_model_test")
    @patch("api.knowledge.claim_rate_limit", return_value=True)
    @patch("api.wiki_search.search_wikipedia", return_value=[])
    def test_coder_model_answers_through_openai_compatible_brain_api(self, search_wikipedia, claim_rate_limit, user_from_header):
        response = TestClient(shared_app).post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer dtr_local_model_test"},
            json={"model": "datara-coder-1m", "max_tokens": 32, "temperature": 0,
                  "messages": [{"role": "user", "content": "Write a function that adds two numbers."}]},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("def add(a, b):", response.json()["choices"][0]["message"]["content"])
        self.assertEqual(response.json()["datara"]["parameter_count"], 1_000_000)


class PersistenceNoOpTests(unittest.TestCase):
    @patch("api.index.turso_configured", return_value=True)
    @patch("api.index.turso_connect")
    def test_empty_batch_is_successful_noop_with_database(self, connect, configured):
        self.assertTrue(persist_records([]))
        connect.assert_not_called()

    @patch("api.index.turso_configured", return_value=False)
    def test_empty_batch_is_not_reported_persisted_without_database(self, configured):
        self.assertFalse(persist_records([]))

    @patch("api.index.turso_configured", return_value=True)
    def test_degraded_duplicate_does_not_replace_better_summary(self, configured):
        connection = sqlite3.connect(":memory:")
        ensure_turso_schema(connection)
        best_summary = "A detailed summary with enough information to be useful to readers and maintain context." * 2
        persist_records([{
            "id": "stable-id", "title": "Stable record title", "summary": best_summary,
            "url": "https://example.test/item", "source": "Example", "quality_score": 90,
            "content_hash": "best-hash", "tags": ["science"],
        }], conn=connection)
        persist_records([{
            "id": "stable-id", "title": "Stable record title", "summary": "Short.",
            "url": "https://example.test/item", "source": "Example", "quality_score": 100,
            "content_hash": "degraded-hash", "tags": [],
        }], conn=connection)
        row = connection.execute("SELECT summary,quality_score,content_hash FROM records WHERE id='stable-id'").fetchone()
        self.assertEqual(row, (best_summary, 90, "best-hash"))
        connection.close()


class ScheduledCollectorEvidenceTests(unittest.TestCase):
    @patch.dict(os.environ, {"CRON_SECRET": "test-only-secret"})
    @patch("api.index.collect")
    def test_vercel_schedule_header_is_recorded_as_scheduled(self, collect):
        request = Request({"type":"http", "headers":[(b"x-vercel-cron-schedule", b"0 3 * * *")]})
        scheduled_collect(request, authorization="Bearer test-only-secret")
        collect.assert_called_once_with(trigger="vercel_cron", scheduler_evidence=True)

    @patch.dict(os.environ, {"CRON_SECRET": "test-only-secret"})
    @patch("api.index.collect")
    def test_github_schedule_header_is_recorded_as_scheduled(self, collect):
        request = Request({"type":"http", "headers":[(b"x-datara-scheduler", b"github-actions")]})
        scheduled_collect(request, authorization="Bearer test-only-secret")
        collect.assert_called_once_with(trigger="github_actions", scheduler_evidence=True)

    @patch.dict(os.environ, {"CRON_SECRET": "test-only-secret"})
    @patch("api.index.collect")
    def test_authorized_manual_request_is_not_mislabeled_as_scheduled(self, collect):
        request = Request({"type":"http", "headers":[]})
        scheduled_collect(request, authorization="Bearer test-only-secret")
        collect.assert_called_once_with(trigger="authorized_request")

    @patch.dict(os.environ, {"CRON_SECRET": ""})
    def test_scheduled_collection_rejects_requests_without_secret(self):
        request = Request({"type":"http", "headers":[]})
        with self.assertRaises(HTTPException) as caught:
            scheduled_collect(request, authorization="")
        self.assertEqual(caught.exception.status_code, 401)


class CorpusCursorTests(unittest.TestCase):
    def setUp(self):
        self.database_uri = "file:datara-corpus-test?mode=memory&cache=shared"
        self.keeper = sqlite3.connect(self.database_uri, uri=True)
        self.keeper.execute("""CREATE TABLE records(
          id TEXT PRIMARY KEY,title TEXT,summary TEXT,url TEXT,source TEXT,category TEXT,
          published TEXT,collected_at TEXT,quality_score INTEGER,content_hash TEXT,tags_json TEXT)""")
        for index in range(3):
            self.keeper.execute("INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?,?)", [
                f"record-{index}", f"Record {index}", "A useful summary", f"https://example.test/{index}",
                "Example", "Science", "", "2026-12-16T00:00:00+00:00", 80, f"hash-{index}", "[]",
            ])
        self.keeper.commit()

    def tearDown(self):
        self.keeper.close()

    @patch.dict(os.environ, {"CRON_SECRET":"test-only-secret"})
    @patch("api.index.turso_configured", return_value=True)
    @patch("api.index.turso_connect")
    def test_cursor_pages_are_stable_when_new_rows_are_inserted(self, connect, configured):
        connect.side_effect = lambda: sqlite3.connect(self.database_uri, uri=True)
        first = model_corpus(authorization="Bearer test-only-secret", limit=2, offset=0,
                             cursor="", cursor_end="", snapshot_at="")
        self.assertEqual(len(first["items"]), 2)
        self.assertEqual(first["total"], 3)

        self.keeper.execute("INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?,?)", [
            "record-new", "Record new", "A useful summary", "https://example.test/new",
            "Example", "Science", "", "2026-12-16T00:00:00+00:00", 80, "hash-new", "[]",
        ])
        self.keeper.commit()
        second = model_corpus(
            authorization="Bearer test-only-secret", limit=2, offset=0, cursor=first["next_cursor"],
            cursor_end=first["cursor_end"], snapshot_at=first["snapshot_at"],
        )
        self.assertEqual([item["id"] for item in second["items"]], ["record-2"])
        self.assertEqual(second["total"], 3)
        self.assertIsNone(second["next_cursor"])

    @patch.dict(os.environ, {"CRON_SECRET":"test-only-secret"})
    @patch("api.index.turso_configured", return_value=True)
    @patch("api.index.turso_connect")
    def test_cursor_rejects_invalid_values(self, connect, configured):
        connect.side_effect = lambda: sqlite3.connect(self.database_uri, uri=True)
        with self.assertRaises(HTTPException) as caught:
            model_corpus(authorization="Bearer test-only-secret", limit=200, offset=0,
                         cursor="not-an-integer", cursor_end="", snapshot_at="")
        self.assertEqual(caught.exception.status_code, 400)


class AuthenticatedBrainCorpusTests(unittest.TestCase):
    def setUp(self):
        self.database_uri = "file:datara-brain-export-test?mode=memory&cache=shared"
        self.keeper = sqlite3.connect(self.database_uri, uri=True)
        self.keeper.execute("""CREATE TABLE records(
          id TEXT PRIMARY KEY,title TEXT,summary TEXT,url TEXT,source TEXT,category TEXT,
          published TEXT,collected_at TEXT,quality_score INTEGER,content_hash TEXT,tags_json TEXT)""")
        for index, source in enumerate(("Wikipedia", "News", "Wikipedia")):
            self.keeper.execute("INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?,?)", [
                f"export-{index}", f"Export {index}", "A source-attributed summary longer than eighty characters. " * 2,
                f"https://en.wikipedia.org/wiki/Export_{index}", source, "Science", "",
                "2026-12-16T00:00:00+00:00", 85, f"hash-{index}", "[]",
            ])
        self.keeper.commit()
        self.endpoint = next(route.endpoint for route in shared_app.routes
                             if getattr(route, "path", None) == "/api/brain/corpus")

    def tearDown(self):
        self.keeper.close()

    @patch("api.personal.user_from_header", return_value="test-user")
    @patch("api.knowledge.claim_rate_limit", return_value=True)
    @patch("api.index.turso_connect")
    def test_export_authenticates_and_pages_only_requested_source(self, connect, rate_limit, authenticate):
        connect.side_effect = lambda: sqlite3.connect(self.database_uri, uri=True)
        first = self.endpoint(authorization="Bearer dtr_test", limit=1, cursor="0",
                              cursor_end="", snapshot_at="", source="Wikipedia")
        second = self.endpoint(authorization="Bearer dtr_test", limit=1, cursor=first["next_cursor"],
                               cursor_end=first["cursor_end"], snapshot_at=first["snapshot_at"],
                               source="Wikipedia")
        self.assertEqual(first["total"], 2)
        self.assertEqual(first["items"][0]["source"], "Wikipedia")
        self.assertEqual(second["items"][0]["source"], "Wikipedia")
        self.assertNotEqual(first["items"][0]["id"], second["items"][0]["id"])
        self.assertEqual(rate_limit.call_count, 2)
        self.assertTrue(authenticate.called)

    @patch("api.personal.user_from_header", side_effect=HTTPException(401, "Invalid DATARA API key"))
    def test_export_rejects_missing_or_invalid_datara_key(self, authenticate):
        with self.assertRaises(HTTPException) as caught:
            self.endpoint(authorization="", limit=10, cursor="0", cursor_end="", snapshot_at="", source="Wikipedia")
        self.assertEqual(caught.exception.status_code, 401)


class CompactModelResponseGuardTests(unittest.TestCase):
    def test_garbled_or_unrelated_model_draft_is_not_returned(self):
        evidence = "Neural networks learn patterns from data through layers that transform inputs into useful representations."
        self.assertFalse(_model_draft_is_grounded("is auts, ands, ands, ands, and a, and, ands", evidence))
        self.assertFalse(_model_draft_is_grounded("The economy grew after policy changes in the latest report.", evidence))

    def test_relevant_model_draft_can_be_returned(self):
        evidence = "Neural networks learn patterns from data through layers that transform inputs into useful representations."
        answer = "Neural networks learn patterns from data through layers and transform inputs into useful representations."
        self.assertTrue(_model_draft_is_grounded(answer, evidence))

    def test_link_only_and_repetitive_decoder_output_is_rejected(self):
        self.assertFalse(_model_draft_is_substantive("https://en.wikipedia.org/wiki/Neural_network"))
        self.assertFalse(_model_draft_is_substantive("Neural network neural network neural network neural network neural network"))
        self.assertTrue(_model_draft_is_substantive("A neural network learns patterns from examples and transforms inputs through connected layers."))

    def test_fallback_keeps_the_retrieved_article_excerpt(self):
        answer = _extractive_brain_answer([{
            "title": "Neural network", "summary": "A neural network learns patterns from data. It uses layers to transform inputs."
        }])
        self.assertIn("Neural network", answer)
        self.assertIn("learns patterns from data", answer)
        self.assertIn("closest answer I found", answer)

    def test_fallback_without_records_explains_what_is_missing(self):
        answer = _extractive_brain_answer([])
        self.assertIn("don't have enough readable information", answer)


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


class PersonalCollectionRetryTests(unittest.TestCase):
    def setUp(self):
        self.database_uri = "file:datara-personal-retries?mode=memory&cache=shared"
        self.keeper = sqlite3.connect(self.database_uri, uri=True)
        self.keeper.executescript("""
          CREATE TABLE datara_personal_state(user_id TEXT PRIMARY KEY,next_source INTEGER NOT NULL DEFAULT 0,last_collected TEXT);
          CREATE TABLE datara_personal_source_retries(user_id TEXT NOT NULL,source_name TEXT NOT NULL,failures INTEGER NOT NULL DEFAULT 0,PRIMARY KEY(user_id,source_name));
          CREATE TABLE datara_personal_sources(user_id TEXT NOT NULL,source_name TEXT NOT NULL,status TEXT NOT NULL,checked_at TEXT NOT NULL,item_count INTEGER NOT NULL DEFAULT 0,error TEXT,PRIMARY KEY(user_id,source_name));
          CREATE TABLE datara_personal_records(user_id TEXT NOT NULL,id TEXT NOT NULL,title TEXT NOT NULL,summary TEXT,url TEXT,source TEXT,category TEXT,published TEXT,collected_at TEXT,quality_score INTEGER,content_hash TEXT,tags_json TEXT,PRIMARY KEY(user_id,id));
        """)
        self.keeper.commit()

    def tearDown(self):
        self.keeper.close()

    @patch("api.personal.SOURCES", [
        {"name":"Feed A","url":"https://a.test/feed","category":"Science"},
        {"name":"Feed B","url":"https://b.test/feed","category":"Science"},
        {"name":"Feed C","url":"https://c.test/feed","category":"Science"},
    ])
    @patch("api.personal.db")
    def test_failed_feed_is_retried_twice_then_cursor_advances(self, database):
        database.side_effect = lambda: sqlite3.connect(self.database_uri, uri=True)
        def parse_source(source):
            if source["name"] == "Feed A":
                raise RuntimeError("offline")
            return []

        with patch("api.personal.parse_feed", side_effect=parse_source) as parse_feed:
            for expected_failures in (1, 2, 0):
                collect_for_user("test-user", count=1)
                state = self.keeper.execute("SELECT next_source FROM datara_personal_state WHERE user_id='test-user'").fetchone()
                retry = self.keeper.execute("SELECT failures FROM datara_personal_source_retries WHERE user_id='test-user' AND source_name='Feed A'").fetchone()
                if expected_failures:
                    self.assertEqual(state[0], 0)
                    self.assertEqual(retry[0], expected_failures)
                else:
                    self.assertEqual(state[0], 1)
                    self.assertEqual(retry[0], 0)
                self.keeper.execute("UPDATE datara_personal_state SET last_collected='2000-01-01T00:00:00+00:00' WHERE user_id='test-user'")
                self.keeper.commit()
            self.assertEqual(parse_feed.call_count, 3)


if __name__ == "__main__":
    unittest.main()
