# microgpt

A small GPT implementation for learning and experimentation.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

```bash
python microgpt.py            # run
ruff check .                  # lint
```

## Layout

```
microgpt.py       all code lives in this one file
data/names.txt    training data (32k names)
pyproject.toml    project metadata
```
