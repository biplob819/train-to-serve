# CPU targets for N1.1. GPU targets (train GPUS=1|2, eval, promote, serve-bench, site) arrive with their nodes.
TEST = PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest -q -c pyproject.toml -o addopts=
.PHONY: prep smoke test lint
prep:  ## download gretelai/synthetic_text_to_sql, filter, split, hash -> data/processed (network)
	uv run python -m t2s prep --source hf --out data/processed
smoke:  ## CPU smoke on the committed fixture -> tmp/smoke (no network)
	uv run python -m t2s smoke --out tmp/smoke
test:
	$(TEST)
lint:
	uv run ruff check .
