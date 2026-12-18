.PHONY: install test lint eval eval-scifact eval-neural

install:
	python -m venv .venv && .venv/bin/pip install -e ".[dev]"

test:
	.venv/bin/pytest -q

lint:
	.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests && .venv/bin/mypy src

eval:
	.venv/bin/sift eval --dataset sample

eval-scifact:
	.venv/bin/sift eval --dataset scifact --out docs/results/scifact-offline.md

eval-neural:
	.venv/bin/pip install -e ".[neural]"
	.venv/bin/sift eval --dataset scifact --embedder neural --reranker cross-encoder --out docs/results/scifact-neural.md
