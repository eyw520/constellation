SHELL := /bin/zsh

.PHONY: install lint check typecheck test fmt hooks dev

install:
	uv sync

fmt: lint

hooks:
	git config core.hooksPath .githooks

dev: hooks install

lint:
	uv run ruff check src/ --unsafe-fixes --fix
	uv run ruff format src/

check:
	uv run ruff check src/
	uv run ruff format --check src/

typecheck:
	uv run mypy src/

test:
	uv run pytest tests/ -v
