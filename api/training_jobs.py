"""Per-account queue for a user-operated Wikipedia training worker."""
import hashlib
import secrets
import time
import uuid
from typing import Literal
from urllib.parse import urlsplit

from fastapi import Cookie, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

LEASE_SECONDS = 1800
SESSION_SECONDS = 8 * 60 * 60
SESSION_COOKIE = "datara_training_session"


def session_schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS datara_training_sessions (
        token_hash TEXT PRIMARY KEY, owner TEXT NOT NULL, key_hash TEXT NOT NULL,
        expires INTEGER NOT NULL)""")

def job_schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS datara_training_jobs (
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, status TEXT NOT NULL,
        phase TEXT NOT NULL, articles INTEGER NOT NULL DEFAULT 0,
        steps INTEGER NOT NULL DEFAULT 0, updated INTEGER NOT NULL,
        created INTEGER NOT NULL, lease_hash TEXT, lease_until INTEGER)""")
    conn.execute("""CREATE UNIQUE INDEX IF NOT EXISTS datara_one_active_training
        ON datara_training_jobs(owner) WHERE status IN ('queued','running')""")
    conn.execute("""CREATE TABLE IF NOT EXISTS datara_training_pairs (
        code_hash TEXT PRIMARY KEY, job_id TEXT UNIQUE NOT NULL)""")


def check_origin(request):
    origin = request.headers.get("origin", "")
    if not origin or urlsplit(origin).netloc != request.headers.get("host"):
        raise HTTPException(403, "Training session requests must come from this site.")


def session_owner(request, token):
    from api.personal import db
    if not token:
        raise HTTPException(401, "Enter your DATARA API key to connect.")
    if request.method != "GET":
        check_origin(request)
    conn = db()
    try:
        session_schema(conn)
        row = conn.execute("""SELECT s.owner FROM datara_training_sessions s
            JOIN datara_accounts a ON a.user_id=s.owner AND a.api_key_hash=s.key_hash
            WHERE s.token_hash=? AND s.expires>? AND a.active=1""",
            [hashlib.sha256(token.encode()).hexdigest(), int(time.time())]).fetchone()
        if not row:
            raise HTTPException(401, "Your training session expired. Enter your DATARA key again.")
        return row[0]
    finally:
        conn.close()


def connection(authorization, session, request):
    from api.personal import db, user_from_header
    owner = user_from_header(authorization) if authorization else session_owner(request, session)
    conn = db()
    job_schema(conn)
    conn.commit()
    return conn, owner


def public_job(row):
    if not row:
        return None
    return dict(zip(("id", "status", "phase", "articles", "steps", "updated", "created"), row))


FIELDS = "id,status,phase,articles,steps,updated,created"


class Progress(BaseModel):
    lease: str = Field(min_length=32, max_length=128)
    phase: Literal["extracting", "training", "completed", "failed"]
    articles: int = Field(ge=0)
    steps: int = Field(ge=0)

class PairCode(BaseModel):
    code: str = Field(min_length=40, max_length=128)

class PairProgress(Progress):
    phase: Literal["extracting", "training", "completed", "failed", "paused"]


def attach_training_routes(app):
    @app.post("/api/training/jobs/link")
    def link_job(body: PairCode, request: Request, authorization: str = Header(default=""),
                 session: str = Cookie(default="", alias=SESSION_COOKIE)):
        conn, owner = connection(authorization, session, request)
        try:
            digest = hashlib.sha256(body.code.encode()).hexdigest()
            existing = conn.execute("""SELECT j.id,j.status,j.phase,j.articles,j.steps,j.updated,j.created
                FROM datara_training_pairs p JOIN datara_training_jobs j ON j.id=p.job_id
                WHERE p.code_hash=? AND j.owner=?""", [digest, owner]).fetchone()
            if existing:
                return {"job": public_job(existing)}
            if conn.execute("SELECT 1 FROM datara_training_pairs WHERE code_hash=?", [digest]).fetchone():
                raise HTTPException(409, "This local run is already linked.")
            row = conn.execute("SELECT id,status FROM datara_training_jobs WHERE owner=? AND status IN ('queued','running')",
                               [owner]).fetchone()
            if row and row[1] != "queued":
                raise HTTPException(409, "A training job is already running for this account.")
            job_id = row[0] if row else uuid.uuid4().hex
            if row and conn.execute("SELECT 1 FROM datara_training_pairs WHERE job_id=?", [job_id]).fetchone():
                raise HTTPException(409, "The queued job is already linked to another local run.")
            if not row:
                now = int(time.time())
                conn.execute("""INSERT INTO datara_training_jobs
                    (id,owner,status,phase,updated,created) VALUES (?,?,'queued','queued',?,?)""",
                    [job_id, owner, now, now])
            conn.execute("INSERT INTO datara_training_pairs VALUES (?,?)", [digest, job_id])
            conn.commit()
            job = conn.execute(f"SELECT {FIELDS} FROM datara_training_jobs WHERE id=? AND owner=?",
                               [job_id, owner]).fetchone()
            return {"job": public_job(job)}
        finally:
            conn.close()

    @app.post("/api/training/pair/claim")
    def claim_pair(body: PairCode):
        from api.personal import db
        conn = db()
        try:
            job_schema(conn)
            now = int(time.time())
            lease = secrets.token_urlsafe(32)
            digest = hashlib.sha256(lease.encode()).hexdigest()
            code_hash = hashlib.sha256(body.code.encode()).hexdigest()
            rows = conn.execute("""UPDATE datara_training_jobs SET status='running',
                phase='extracting',lease_hash=?,lease_until=?,updated=?
                WHERE id=(SELECT job_id FROM datara_training_pairs WHERE code_hash=?)
                AND (status='queued' OR (status='running' AND lease_until<?)) RETURNING id""",
                [digest, now + LEASE_SECONDS, now, code_hash, now]).fetchall()
            conn.commit()
            return {"job_id": rows[0][0] if rows else None, "lease": lease if rows else None}
        finally:
            conn.close()

    @app.post("/api/training/pair/{job_id}/progress")
    def pair_progress(job_id: str, body: PairProgress):
        from api.personal import db
        conn = db()
        try:
            now = int(time.time())
            status = "queued" if body.phase == "paused" else body.phase if body.phase in ("completed", "failed") else "running"
            phase = "queued" if body.phase == "paused" else body.phase
            digest = hashlib.sha256(body.lease.encode()).hexdigest()
            rows = conn.execute("""UPDATE datara_training_jobs SET status=?,phase=?,articles=?,
                steps=?,updated=?,lease_until=?,lease_hash=CASE WHEN ?='queued' THEN NULL ELSE lease_hash END
                WHERE id=? AND status='running'
                AND lease_hash=? AND lease_until>=?
                AND id IN (SELECT job_id FROM datara_training_pairs) RETURNING id""",
                [status, phase, body.articles, body.steps, now, now + LEASE_SECONDS, status,
                 job_id, digest, now]).fetchall()
            conn.commit()
            if not rows:
                raise HTTPException(409, "Training lease expired or was replaced.")
            return {"ok": True}
        finally:
            conn.close()

    @app.post("/api/training/session")
    def connect_session(request: Request, response: Response, authorization: str = Header(default="")):
        from api.personal import db, user_from_header
        check_origin(request)
        owner = user_from_header(authorization)
        key_hash = hashlib.sha256(authorization[7:].strip().encode()).hexdigest()
        token = secrets.token_urlsafe(48)
        conn = db()
        try:
            session_schema(conn)
            now = int(time.time())
            conn.execute("DELETE FROM datara_training_sessions WHERE expires<=?", [now])
            conn.execute("INSERT INTO datara_training_sessions VALUES (?,?,?,?)",
                         [hashlib.sha256(token.encode()).hexdigest(), owner, key_hash, now + SESSION_SECONDS])
            conn.commit()
        finally:
            conn.close()
        secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").split(",")[0].strip() == "https"
        response.set_cookie(SESSION_COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                            secure=secure, samesite="strict", path="/api/training")
        response.headers["Cache-Control"] = "no-store"
        return {"connected": True}

    @app.delete("/api/training/session")
    def disconnect_session(request: Request, response: Response,
                           session: str = Cookie(default="", alias=SESSION_COOKIE)):
        from api.personal import db
        check_origin(request)
        if session:
            conn = db()
            try:
                session_schema(conn)
                conn.execute("DELETE FROM datara_training_sessions WHERE token_hash=?",
                             [hashlib.sha256(session.encode()).hexdigest()])
                conn.commit()
            finally:
                conn.close()
        response.delete_cookie(SESSION_COOKIE, path="/api/training", samesite="strict")
        response.headers["Cache-Control"] = "no-store"
        return {"connected": False}

    @app.get("/api/training/jobs")
    def latest_job(request: Request, response: Response, authorization: str = Header(default=""),
                   session: str = Cookie(default="", alias=SESSION_COOKIE)):
        response.headers["Cache-Control"] = "no-store"
        conn, owner = connection(authorization, session, request)
        try:
            row = conn.execute(f"SELECT {FIELDS} FROM datara_training_jobs WHERE owner=? ORDER BY created DESC, id DESC LIMIT 1", [owner]).fetchone()
            return {"job": public_job(row)}
        finally:
            conn.close()

    @app.post("/api/training/jobs")
    def create_job(request: Request, authorization: str = Header(default=""),
                   session: str = Cookie(default="", alias=SESSION_COOKIE)):
        conn, owner = connection(authorization, session, request)
        try:
            now = int(time.time())
            conn.execute("""INSERT OR IGNORE INTO datara_training_jobs
                (id,owner,status,phase,updated,created) VALUES (?,?,'queued','queued',?,?)""",
                [uuid.uuid4().hex, owner, now, now])
            conn.commit()
            row = conn.execute(f"SELECT {FIELDS} FROM datara_training_jobs WHERE owner=? AND status IN ('queued','running')", [owner]).fetchone()
            return {"job": public_job(row)}
        finally:
            conn.close()

    @app.post("/api/training/jobs/claim")
    def claim_job(request: Request, authorization: str = Header(default=""),
                  session: str = Cookie(default="", alias=SESSION_COOKIE)):
        conn, owner = connection(authorization, session, request)
        try:
            now = int(time.time())
            lease = secrets.token_urlsafe(32)
            digest = hashlib.sha256(lease.encode()).hexdigest()
            rows = conn.execute(f"""UPDATE datara_training_jobs
                SET status='running',phase='extracting',lease_hash=?,lease_until=?,updated=?
                WHERE owner=? AND (status='queued' OR (status='running' AND lease_until<?))
                AND id NOT IN (SELECT job_id FROM datara_training_pairs)
                RETURNING {FIELDS}""", [digest, now + LEASE_SECONDS, now, owner, now]).fetchall()
            conn.commit()
            row = rows[0] if rows else None
            return {"job": public_job(row), "lease": lease if row else None}
        finally:
            conn.close()

    @app.post("/api/training/jobs/{job_id}/retry")
    def retry_job(job_id: str, request: Request, authorization: str = Header(default=""),
                  session: str = Cookie(default="", alias=SESSION_COOKIE)):
        conn, owner = connection(authorization, session, request)
        try:
            rows = conn.execute("""UPDATE datara_training_jobs SET status='queued',phase='queued',
                lease_hash=NULL,lease_until=NULL,updated=? WHERE id=? AND owner=? AND status='failed'
                AND NOT EXISTS (SELECT 1 FROM datara_training_jobs WHERE owner=?
                    AND status IN ('queued','running')) RETURNING """ + FIELDS,
                [int(time.time()), job_id, owner, owner]).fetchall()
            conn.commit()
            if not rows:
                raise HTTPException(409, "This job cannot be retried while another job is active.")
            return {"job": public_job(rows[0])}
        finally:
            conn.close()

    @app.post("/api/training/jobs/{job_id}/progress")
    def update_job(job_id: str, body: Progress, request: Request, authorization: str = Header(default=""),
                   session: str = Cookie(default="", alias=SESSION_COOKIE)):
        conn, owner = connection(authorization, session, request)
        try:
            now = int(time.time())
            status = body.phase if body.phase in ("completed", "failed") else "running"
            digest = hashlib.sha256(body.lease.encode()).hexdigest()
            rows = conn.execute("""UPDATE datara_training_jobs SET status=?,phase=?,articles=?,
                steps=?,updated=?,lease_until=? WHERE id=? AND owner=? AND status='running'
                AND lease_hash=? AND lease_until>=? RETURNING id""",
                [status, body.phase, body.articles, body.steps, now, now + LEASE_SECONDS,
                 job_id, owner, digest, now]).fetchall()
            conn.commit()
            if not rows:
                raise HTTPException(409, "Training lease expired or was replaced.")
            return {"ok": True}
        finally:
            conn.close()

    @app.post("/api/training/jobs/{job_id}/release")
    def release_job(job_id: str, body: Progress, request: Request, authorization: str = Header(default=""),
                    session: str = Cookie(default="", alias=SESSION_COOKIE)):
        conn, owner = connection(authorization, session, request)
        try:
            digest = hashlib.sha256(body.lease.encode()).hexdigest()
            rows = conn.execute("""UPDATE datara_training_jobs SET status='queued',phase='queued',
                lease_hash=NULL,lease_until=NULL,updated=? WHERE id=? AND owner=?
                AND status='running' AND lease_hash=? RETURNING id""",
                [int(time.time()), job_id, owner, digest]).fetchall()
            conn.commit()
            if not rows:
                raise HTTPException(409, "Training lease was replaced.")
            return {"ok": True}
        finally:
            conn.close()
