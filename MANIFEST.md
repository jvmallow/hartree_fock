# MANIFEST

Map of the `jvmallow/hartree_fock` repository. Every tracked file is covered by
one row or glob below; check with `python .github/check_manifest.py`.
Update this file in the same PR that adds, moves, or deletes a file.

## Start here

1. `CLAUDE.md` — conventions and working rules
2. `hartree_fock/__init__.py` — package docs and public API
3. `hartree_fock/notebook.py` — the solver and the notebook

## Task index

- Change the solver: `hartree_fock/notebook.py`; test in `hartree_fock/_test/test_solver.py`; run `hartree_fock/_validate/validate_energies.py` and update its `README.md`
- Add a term: `P_TERMS` or `SS_TERMS`, and `energy_functional`, in `hartree_fock/notebook.py`
- Change the notebook text or plots: the `@app.cell` blocks at the end of `hartree_fock/notebook.py`
- Add a CLI option: `hartree_fock/cli.py`, `hartree_fock/__init__.py` Syntax section, `skills/hartree-fock/SKILL.md`
- Release: `pyproject.toml` version; see the eudoxys-package skill checklist

## Package

| Path | Purpose | Notes |
|---|---|---|
| `hartree_fock/__init__.py` | package docs, re-exports | pdoc landing page |
| `hartree_fock/cli.py` | CLI `main()` | entry point `hartree_fock`; tested by `_test/test_cli.py` |
| `hartree_fock/notebook.py` | solver and Marimo notebook | tested by `_test/test_solver.py` and `_test/test_notebook.py` |

## Tests and validation

| Path | Purpose | Notes |
|---|---|---|
| `hartree_fock/_test/README.md` | how to run tests | |
| `hartree_fock/_test/test_*.py` | tests | fast |
| `hartree_fock/_validate/README.md` | validation method and results | |
| `hartree_fock/_validate/validate_energies.py` | comparison with published energies | run by hand |

## AI skill

| Path | Purpose | Notes |
|---|---|---|
| `skills/hartree-fock/SKILL.md` | instructions for AI agents that use the package | examples tested by `_test/test_skill.py` |

## Repository

| Path | Purpose | Notes |
|---|---|---|
| `README.md` | user overview | |
| `CLAUDE.md` | assistant guidance | |
| `MANIFEST.md` | this file | |
| `CONTRIBUTING.md` | contributor guide | approved-issue rule |
| `TODO.md` | roadmap | |
| `pyproject.toml` | packaging | version here |
| `requirements.txt` | dependencies | |
| `Makefile` | `make docs`, `make test` | |
| `LICENSE` | MIT | |
| `.gitignore` | GitHub Python template | |
| `.gitattributes` | line endings | |
| `hartree_fock/.gitignore` | generated-output ignores | |
| `.github/workflows/*.yaml` | CI: tests, docs, approved-issue check, issue assignment | |
| `.github/check_manifest.py` | checks this file | |

## Don't read

`docs/` (generated), `.venv/`, `htmlcov/`, `**/__marimo__/` session files.
