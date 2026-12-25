"""Link a standalone Phase 2 run to its DATARA account using a private code."""
import argparse
import json
import os
from pathlib import Path
import re
import secrets
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from training.wiki_worker import ARTIFACTS, Client


def post(base, path, body):
    request = Request(base + "/api/training/pair" + path, method="POST",
                      data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def main():
    if os.name == "nt":
        import truststore
        truststore.inject_into_ssl()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--base", default="https://datara-xi.vercel.app")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{32}", args.run_id):
        parser.error("Expected a 32-character run ID.")
    folder = ARTIFACTS / args.run_id
    if not (folder / "status.json").is_file():
        parser.error("This local run has no status file.")
    base = Client(args.base, "").base
    code_file = folder / "pairing-code.txt"
    if not code_file.exists():
        with code_file.open("x", encoding="utf-8") as handle:
            handle.write(secrets.token_urlsafe(48))
    code = code_file.read_text(encoding="utf-8").strip()
    print(f"Private pairing code: {code_file}. Paste its contents into Input > Link local run.", flush=True)
    job = lease = None
    while True:
        try:
            if not job:
                claim = post(base, "/claim", {"code": code})
                job, lease = claim.get("job_id"), claim.get("lease")
            if job and lease:
                state = json.loads((folder / "status.json").read_text(encoding="utf-8"))
                phase = state["phase"]
                if phase not in ("extracting", "training", "completed", "failed", "paused"):
                    raise ValueError("Unknown local phase.")
                if phase in ("extracting", "training") and time.time() - state["updated"] > 300:
                    phase = "failed"
                    print("The local worker has stopped updating its status.", flush=True)
                post(base, "/" + job + "/progress", {"lease": lease, "phase": phase,
                     "articles": state["articles"], "steps": state["steps"]})
                if phase in ("completed", "failed", "paused"):
                    print(f"Local run is {phase}; status sent to DATARA.", flush=True)
                    return
        except HTTPError as exc:
            if exc.code == 409:
                job = lease = None
            else:
                print(f"DATARA returned HTTP {exc.code}; retrying.", flush=True)
        except (OSError, URLError, ValueError) as exc:
            print(f"Could not sync status: {type(exc).__name__}; retrying.", flush=True)
        time.sleep(60)


if __name__ == "__main__":
    main()
