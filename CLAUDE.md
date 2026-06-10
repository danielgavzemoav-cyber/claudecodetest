# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- Python 3.10.12 with a virtualenv at `.venv/`
- Activate: `source .venv/bin/activate`

## Running

```bash
python main.py
```

## GitHub sync

**Repo**: `git@github.com:danielgavzemoav-cyber/claudecodetest.git`

A `Stop` hook in `.claude/settings.json` automatically commits and pushes all changes at the end of every Claude Code session. Each auto-commit is timestamped:

```
snapshot: YYYY-MM-DD HH:MM — auto-saved
```

This means the commit just before your current session is always the safe rollback point. To restore the last known-good state:

```bash
# See recent snapshots
git log --oneline

# Roll back to the commit before the last session (replace <hash> from git log)
git checkout <hash> -- .
git commit -m "revert: restore pre-session snapshot <hash>"
```

Manual commits (for intentional milestones) should use a descriptive prefix:

```
feat: add X
fix: correct Y
refactor: simplify Z
```

## Project structure

| File | Purpose |
|---|---|
| `mil_tool.ipynb` | Main deliverable — run this in Google Colab (Runtime → GPU) |
| `mil_tool_local.py` | Shared model definitions (`GatedAttentionMIL`, `PatchExtractor`, `CONFIG`) |
| `main.py` | Local smoke test — verifies the model builds and forward-passes cleanly |

## MIL architecture

- **Model**: Gated Attention MIL (ABMIL, Ilse et al. 2018) — gated attention (`tanh × sigmoid`) is more robust to similar-looking instances than standard attention
- **Patch pipeline**: each image → `grid × grid` non-overlapping patches → `PatchEncoder` CNN → L2-normalized features → attention aggregation → bag classifier
- **Similar-object handling**: L2 normalization + gated attention (two branches must agree) + patch granularity
- **Demo dataset**: CIFAR-10 bags, target class = truck (class 9, visually similar to automobile — class 1)
- **Split**: 80/20 stratified train/test

## Running locally (smoke test)

```bash
source .venv/bin/activate
python main.py
```
