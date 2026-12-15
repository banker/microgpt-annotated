# microgpt annotated

This is Andrej Karpathy's [microgpt](https://karpathy.github.io/2026/02/12/microgpt/) with revisions that help me better understand it.

I've lightly restructured the code, added substantial comments, and renamed a number of variables to better clarify the ideas. I've been peppering Claude with lots of questions to better understand the core algorithm, so
some of these comments may appear a bit Claude-esque. But to be sure I'm actually learning, I've typed it all in myself.

I still don't fully understand how transformers work, but the fog is slowly clearing.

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
