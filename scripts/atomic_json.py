"""Atomic JSON publication with bounded retries for Windows sharing conflicts."""
import json
import os
from pathlib import Path
import time
import uuid


def write_json(path, data, *, retry_seconds=30.0):
    path = Path(path)
    payload = json.dumps(data, indent=2)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    deadline = time.monotonic() + retry_seconds
    warned = False
    written = False
    try:
        while True:
            try:
                if not written:
                    temporary.write_text(payload, encoding='utf-8')
                    written = True
                temporary.replace(path)
                return
            except PermissionError:
                if time.monotonic() >= deadline:
                    raise
                if not warned:
                    print(f'STATE_WRITE_RETRY file={path.name} timeout_seconds={retry_seconds}', flush=True)
                    warned = True
                time.sleep(min(0.1, max(0., deadline-time.monotonic())))
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except PermissionError:
            pass
