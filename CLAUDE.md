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

## Project state

New project — no test framework, linter, or build tooling configured yet.
