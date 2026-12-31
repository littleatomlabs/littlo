# Makefile — `make check` (ruff + pytest) is the green gate for merging to main.
.PHONY: sync lint test check
sync:
	uv sync --extra dev
lint:
	uv run ruff check . && uv run ruff format --check .
test:
	OI_DATA_DIR=$${OI_DATA_DIR:-$(CURDIR)/data} uv run pytest -q
check: lint test
