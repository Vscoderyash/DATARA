"""Per-account queue for a user-operated Wikipedia training worker."""
import hashlib
import secrets
import time
import uuid
from typing import Literal

from fastapi import Header, HTTPException
from pydantic import BaseModel, Field

LEASE_SECONDS = 1800


def connection(authorization):
    from api.personal import db, user_from_header
    owner = user_from_header(authorization)
    conn = db()
    conn.execute("""CREATE TABLE IF NOT EXISTS datara_training_jobs (
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, status TEXT NOT NULL,
        phase TEXT NOT NULL, articles INTEGER NOT NULL DEFAULT 0,
        steps INTEGER NOT NULL DEFAULT 0, updated INTEGER NOT NULL,
        created INTEGER NOT NULL, lease_hash TEXT, lease_until INTEGER)""")
    conn.execute("""CREATE UNIQUE INDEX IF NOT EXISTS datara_one_active_training
        ON datara_training_jobs(owner) WHERE status IN ('queued','running')""")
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


def attach_training_routes(app):
    @app.get("/api/training/jobs")
    def latest_job(authorization: str = Header(default="")):
        conn, owner = connection(authorization)
        try:
            row = conn.execute(f"SELECT {FIELDS} FROM datara_training_jobs WHERE owner=? ORDER BY created DESC, rowid DESC LIMIT 1", [owner]).fetchone()
            return {"job": public_job(row)}
        finally:
            conn.close()

    @app.post("/api/training/jobs")
    def create_job(authorization: str = Header(default="")):
        conn, owner = connection(authorization)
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
    def claim_job(authorization: str = Header(default="")):
        conn, owner = connection(authorization)
        try:
            now = int(time.time())
            lease = secrets.token_urlsafe(32)
            digest = hashlib.sha256(lease.encode()).hexdigest()
            rows = conn.execute(f"""UPDATE datara_training_jobs
                SET status='running',phase='extracting',lease_hash=?,lease_until=?,updated=?
                WHERE owner=? AND (status='queued' OR (status='running' AND lease_until<?))
                RETURNING {FIELDS}""", [digest, now + LEASE_SECONDS, now, owner, now]).fetchall()
            conn.commit()
            row = rows[0] if rows else None
            return {"job": public_job(row), "lease": lease if row else None}
        finally:
            conn.close()

    @app.post("/api/training/jobs/{job_id}/retry")
    def retry_job(job_id: str, authorization: str = Header(default="")):
        conn, owner = connection(authorization)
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
    def update_job(job_id: str, body: Progress, authorization: str = Header(default="")):
        conn, owner = connection(authorization)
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
    def release_job(job_id: str, body: Progress, authorization: str = Header(default="")):
        conn, owner = connection(authorization)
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
