"""Tiny .env loader (no extra package). Importing this loads `.env` from the project folder.

Real environment variables win over the file. Placeholder values copied from
.env.example (like `your-gemma-api-key` or `ser.xxxx...`) are ignored.
"""

import os
from pathlib import Path


def load_env(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent / ".env"
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if not value or value.startswith("your-") or "xxxxxxxx" in value:
            continue
        os.environ.setdefault(key, value)


load_env()
