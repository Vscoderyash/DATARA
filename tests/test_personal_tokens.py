import hashlib
import sqlite3
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from fastapi import HTTPException
from fastapi import Response

from api import personal


class NonClosingConnection:
    def __init__(self, connection):
        self.connection = connection

    def execute(self, *args, **kwargs):
        return self.connection.execute(*args, **kwargs)

    def close(self):
        pass

    def commit(self):
        self.connection.commit()

    def rollback(self):
        self.connection.rollback()


class PersonalTokenScopeTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute("CREATE TABLE datara_accounts(user_id TEXT, api_key_hash TEXT, active INTEGER)")
        self.connection.execute("""CREATE TABLE datara_jarvis_sessions(
            token_hash TEXT, user_id TEXT, created_at TEXT, expires_at TEXT, revoked_at TEXT,
            model_id TEXT, max_tokens INTEGER, temperature REAL)""")
        self.connection.execute("""CREATE TABLE datara_jarvis_codes(
            code_hash TEXT, user_id TEXT, created_at TEXT, expires_at TEXT,
            model_id TEXT, max_tokens INTEGER, temperature REAL, used_at TEXT)""")
        self.api_key = "dtr_test-personal-key"
        self.connect_token = "dta_test-jarvis-connect-token"
        self.connection.execute(
            "INSERT INTO datara_accounts VALUES(?,?,1)",
            ("usr_test", hashlib.sha256(self.api_key.encode()).hexdigest()),
        )
        expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        self.connection.execute(
            "INSERT INTO datara_jarvis_sessions VALUES(?,?,?,?,NULL,?,?,?)",
            (hashlib.sha256(self.connect_token.encode()).hexdigest(), "usr_test", datetime.now(timezone.utc).isoformat(), expires, "datara-coder-1m", 96, 0.2),
        )
        self.connection.commit()
        self.db_patch = patch.object(personal, "db", lambda: NonClosingConnection(self.connection))
        self.db_patch.start()

    def tearDown(self):
        self.db_patch.stop()
        self.connection.close()

    def test_temporary_token_is_limited_to_explicit_jarvis_routes(self):
        with self.assertRaises(HTTPException):
            personal.user_from_header("Bearer " + self.connect_token)
        self.assertEqual(personal.user_from_header("Bearer " + self.connect_token, allow_jarvis=True), "usr_test")
        session = personal.jarvis_session_from_header("Bearer " + self.connect_token)
        self.assertEqual(session["model"], "datara-coder-1m")
        self.assertEqual(session["max_tokens"], 96)
        self.assertEqual(session["temperature"], 0.2)

    def test_revoked_or_expired_jarvis_tokens_are_rejected(self):
        self.connection.execute(
            "UPDATE datara_jarvis_sessions SET revoked_at=?",
            (datetime.now(timezone.utc).isoformat(),),
        )
        self.connection.commit()
        with self.assertRaises(HTTPException):
            personal.user_from_header("Bearer " + self.connect_token, allow_jarvis=True)
        expired = (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat()
        self.connection.execute("UPDATE datara_jarvis_sessions SET revoked_at=NULL, expires_at=?", (expired,))
        self.connection.commit()
        with self.assertRaises(HTTPException):
            personal.user_from_header("Bearer " + self.connect_token, allow_jarvis=True)

    def test_permanent_key_keeps_normal_personal_scope(self):
        self.assertEqual(personal.user_from_header("Bearer " + self.api_key), "usr_test")

    def test_exchange_consumes_code_and_stores_only_connection_token_hash(self):
        code = "jrc_test-authorization-code-with-enough-entropy"
        expires = (datetime.now(timezone.utc) + timedelta(minutes=2)).isoformat()
        self.connection.execute(
            "INSERT INTO datara_jarvis_codes VALUES(?,?,?,?,?,?,?,NULL)",
            (hashlib.sha256(code.encode()).hexdigest(), "usr_test", datetime.now(timezone.utc).isoformat(), expires, "datara-coder-1m", 96, 0.2),
        )
        self.connection.commit()
        result = personal.exchange_jarvis(personal.JarvisExchangeRequest(authorization_code=code), Response())
        self.assertTrue(result["access_token"].startswith("dta_"))
        self.assertEqual(result["model"], "datara-coder-1m")
        self.assertEqual(result["max_tokens"], 96)
        self.assertEqual(result["temperature"], 0.2)
        token_hash = hashlib.sha256(result["access_token"].encode()).hexdigest()
        self.assertEqual(self.connection.execute("SELECT token_hash FROM datara_jarvis_sessions WHERE token_hash=?", (token_hash,)).fetchone()[0], token_hash)
        self.assertEqual(personal.user_from_header("Bearer " + result["access_token"], allow_jarvis=True), "usr_test")
        with self.assertRaises(HTTPException):
            personal.exchange_jarvis(personal.JarvisExchangeRequest(authorization_code=code), Response())

    def test_authorization_code_is_hashed_and_bound_to_model_settings(self):
        response = Response()
        result = personal.authorize_jarvis(
            personal.JarvisAuthorizeRequest(model="datara-1m", max_tokens=64, temperature=0.5),
            response,
            "Bearer " + self.api_key,
        )
        digest = hashlib.sha256(result["authorization_code"].encode()).hexdigest()
        row = self.connection.execute(
            "SELECT user_id,model_id,max_tokens,temperature,used_at FROM datara_jarvis_codes WHERE code_hash=?",
            (digest,),
        ).fetchone()
        self.assertEqual(row, ("usr_test", "datara-1m", 64, 0.5, None))
        self.assertEqual(response.headers["Cache-Control"], "no-store")


if __name__ == "__main__":
    unittest.main()
