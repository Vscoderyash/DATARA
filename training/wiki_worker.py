"""Run an account's Phase 2 Wikipedia job on a machine you control."""
import argparse
import bz2
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

DUMP_URL = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2"
ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "training" / "artifacts" / "phase2"


class Client:
    def __init__(self, base, key):
        parts = urlsplit(base)
        if not (parts.scheme == "https" or
                (parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1"))):
            raise ValueError("Use an HTTPS DATARA address, or localhost for development.")
        if parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError("Use a base address without credentials, query or fragment.")
        self.base, self.key = base.rstrip("/"), key

    def post(self, path, data=None):
        request = Request(self.base + "/api/training/jobs" + path,
                          data=json.dumps(data or {}).encode(), method="POST",
                          headers={"Authorization": "Bearer " + self.key,
                                   "Content-Type": "application/json"})
        with urlopen(request, timeout=30) as response:
            return json.load(response)


class Reporter:
    def __init__(self, client, job, lease):
        self.client, self.job, self.lease = client, job, lease
        self.phase = "extracting"
        self.articles = self.steps = 0
        self.stop = threading.Event()
        self.lost = threading.Event()

    def send(self, phase=None, endpoint="progress"):
        return self.client.post("/" + self.job + "/" + endpoint,
                                {"lease": self.lease, "phase": phase or self.phase,
                                 "articles": self.articles, "steps": self.steps})

    def heartbeat(self):
        while not self.stop.wait(60):
            try:
                self.send()
            except HTTPError as exc:
                if exc.code in (401, 403, 409):
                    self.lost.set()
                    return
            except OSError:
                pass

    def check(self):
        if self.lost.is_set():
            raise RuntimeError("The training lease was lost. Restart the worker to reclaim the job.")


class LocalReporter(Reporter):
    def __init__(self, folder):
        super().__init__(None, folder.name, None)
        self.folder = folder

    def send(self, phase=None, endpoint="progress"):
        state = {"run_id": self.job, "phase": "paused" if endpoint == "release" else phase or self.phase,
                 "articles": self.articles, "steps": self.steps, "updated": int(time.time())}
        temp = self.folder / f"status-{threading.get_ident()}.tmp"
        temp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temp.replace(self.folder / "status.json")


def corpus_db(folder):
    conn = sqlite3.connect(folder / "articles.sqlite")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS articles (
        id INTEGER PRIMARY KEY, title TEXT NOT NULL, url TEXT NOT NULL,
        text TEXT NOT NULL, digest TEXT UNIQUE NOT NULL)""")
    conn.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    return conn


def meta(conn, key):
    row = conn.execute("SELECT value FROM metadata WHERE key=?", [key]).fetchone()
    return row[0] if row else None


def set_meta(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO metadata VALUES (?,?)", [key, value])


def clean_wikitext(raw):
    import mwparserfromhell
    raw = re.sub(r"<!--.*?-->|<ref\b[^>]*>.*?</ref\s*>|<ref\b[^>]*/\s*>", " ", raw,
                 flags=re.I | re.S)
    code = mwparserfromhell.parse(raw)
    for tag in list(code.filter_tags()):
        if str(tag.tag).casefold() in ("gallery", "math", "timeline", "score"):
            try:
                code.remove(tag, recursive=True)
            except ValueError:
                pass
    text = code.strip_code(normalize=True, collapse=True)
    text = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def extract(folder, reporter):
    conn = corpus_db(folder)
    try:
        reporter.articles = conn.execute("SELECT count(*) FROM articles").fetchone()[0]
        if meta(conn, "complete") == "1":
            return
        request = Request(DUMP_URL, headers={"User-Agent": "DATARA-training/2.0"})
        with urlopen(request, timeout=120) as response:
            fingerprint = json.dumps([response.headers.get("ETag"),
                                      response.headers.get("Last-Modified"),
                                      response.headers.get("Content-Length")])
            if fingerprint == "[null, null, null]":
                raise RuntimeError("The dump server did not identify the snapshot; cannot safely resume.")
            old = meta(conn, "snapshot")
            if old and old != fingerprint:
                raise RuntimeError("The latest dump changed. Start a new job for the new snapshot.")
            set_meta(conn, "snapshot", fingerprint)
            set_meta(conn, "source", DUMP_URL)
            conn.commit()
            with bz2.BZ2File(response) as stream:
                events = ET.iterparse(stream, events=("start", "end"))
                _, root = next(events)
                pages = 0
                for event, page in events:
                    if event != "end" or not page.tag.endswith("}page"):
                        continue
                    pages += 1
                    reporter.check()
                    ns = page.findtext("{*}ns")
                    page_id = page.findtext("{*}id")
                    title = page.findtext("{*}title")
                    raw = page.findtext("{*}revision/{*}text") or ""
                    if ns == "0" and page_id and title and raw and page.find("{*}redirect") is None:
                        exists = conn.execute("SELECT 1 FROM articles WHERE id=?", [int(page_id)]).fetchone()
                        if not exists:
                            text = clean_wikitext(raw)
                            if len(text) >= 100:
                                digest = hashlib.sha256(text.casefold().encode()).hexdigest()
                                cursor = conn.execute("INSERT OR IGNORE INTO articles VALUES (?,?,?,?,?)",
                                    [int(page_id), title, "https://en.wikipedia.org/?curid=" + page_id,
                                     text, digest])
                                reporter.articles += max(0, cursor.rowcount)
                    if pages % 500 == 0:
                        conn.commit()
                        print(f"Extracted {reporter.articles:,} articles", flush=True)
                    root.clear()
        set_meta(conn, "complete", "1")
        conn.commit()
    finally:
        conn.close()


def main():
    if os.name == "nt":
        import truststore
        truststore.inject_into_ssl()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="https://datara-xi.vercel.app")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--standalone", action="store_true",
                        help="Run locally without a DATARA key; status is saved to disk.")
    parser.add_argument("--resume-from", help="Resume a local run ID, or attach it to a queued job.")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.resume_from and not re.fullmatch(r"[0-9a-f]{32}", args.resume_from):
        parser.error("--resume-from must be a 32-character run ID.")
    if args.resume_from and not (ARTIFACTS / args.resume_from).is_dir():
        parser.error("The specified local run does not exist.")
    if args.standalone:
        job = args.resume_from or uuid.uuid4().hex
        folder = ARTIFACTS / job
        folder.mkdir(parents=True, exist_ok=True)
        reporter = LocalReporter(folder)
    else:
        key = os.environ.get("DATARA_API_KEY") or getpass.getpass("DATARA API key: ").strip()
        if not key.startswith("dtr_"):
            raise SystemExit("Enter a DATARA API key beginning with dtr_.")
        client = Client(args.base, key)
        claim = client.post("/claim")
        if not claim.get("job"):
            raise SystemExit("No queued job. Create one in the Input tab first.")
        job = claim["job"]["id"]
        if not re.fullmatch(r"[0-9a-f]{32}", job):
            raise SystemExit("Invalid job ID.")
        folder = ARTIFACTS / (args.resume_from or job)
        folder.mkdir(parents=True, exist_ok=True)
        reporter = Reporter(client, job, claim["lease"])
    thread = threading.Thread(target=reporter.heartbeat, daemon=True)
    thread.start()
    try:
        print(f"Running job {job}. Data is stored in {folder}", flush=True)
        reporter.send()
        extract(folder, reporter)
        reporter.phase = "training"
        reporter.send()
        from training.wiki_train import train
        train(folder, reporter, args.batch_size)
        reporter.send("completed")
        print("Training complete. The checkpoint is local; see training/README.md for deployment.", flush=True)
    except KeyboardInterrupt:
        reporter.stop.set()
        reporter.send(endpoint="release")
        print(f"Job paused. Resume on this machine with --resume-from {folder.name}.")
    except Exception:
        reporter.stop.set()
        try:
            reporter.send("failed")
        except OSError:
            pass
        raise
    finally:
        reporter.stop.set()
        thread.join(timeout=2)


if __name__ == "__main__":
    main()
