"""conftest.py — test-wide defaults. Only one: in a clone with no project folder above it (the public code export),
OI_DATA_DIR defaults to <repo>/data, so a bare `uv run pytest` collects like `make check` does.
Inside the private project (CLAUDE.md, its marker file, above the repo) nothing changes: the loaders find <project>/data themselves."""

import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if "OI_DATA_DIR" not in os.environ and not any((p / "CLAUDE.md").exists() for p in _REPO.parents):
    os.environ["OI_DATA_DIR"] = str(_REPO / "data")
