"""Bounded network helpers shared by DATARA collectors."""
import socket
import time
from urllib.error import HTTPError, URLError
from urllib.request import urlopen


RETRYABLE_HTTP_STATUS = {408, 425, 429, 500, 502, 503, 504}


def fetch_bytes(request, *, timeout=8, max_bytes=2_000_000, attempts=2):
    """Fetch a bounded response and retry transient failures a limited number of times."""
    attempts = max(1, min(int(attempts), 3))
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = response.read(max_bytes + 1)
                if len(payload) > max_bytes:
                    raise ValueError("Source response exceeded the configured size limit")
                return payload
        except HTTPError as exc:
            retryable = exc.code in RETRYABLE_HTTP_STATUS and attempt + 1 < attempts
            exc.close()
            if not retryable:
                raise
        except (URLError, TimeoutError, socket.timeout, ConnectionError):
            if attempt + 1 >= attempts:
                raise
        time.sleep(min(0.25 * (2 ** attempt), 1.0))
    raise RuntimeError("Source request failed after bounded retries")
