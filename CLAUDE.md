# CLAUDE.md

Guidance for Claude when working in the `jvmallow/hartree_fock` repository.
The repository follows the Eudoxys package conventions in the `eudoxys-package`
skill (`eudoxys/claude`), adapted to the `jvmallow` organization. This file
records only what is specific to this package.

## What this is

A numerical Hartree-Fock solver for atoms and a Marimo teaching notebook, for
Python 3.12 (alpha). Inputs are a nuclear charge, a configuration, and an LS
term. Outputs are orbitals, orbital energies, screening constants, and the total
energy. The method is that of Bagus and Mallow (2026).

- Docs site: https://www.jvmallow.org/hartree_fock (pdoc from docstrings)
- Maintainer: David P. Chassin
- CLI entry point: `hartree_fock` -> `hartree_fock.cli:main`

## Where things are

- `skills/hartree-fock/SKILL.md`: how to use the package. Its examples are
  tested.
- `MANIFEST.md`: map of every file, a task index, and what not to read.
  Read it first instead of listing folders.

There are no sibling Eudoxys dependencies.

## Differences from the Eudoxys conventions

- Links use `github.com/jvmallow` and `www.jvmallow.org`.
- `epm` installs only from the `eudoxys` organization, so installation is by
  `pip`. The `eudoxys` keyword is omitted, because it marks an official Eudoxys
  release.
- There is no `DESIGN.md`. The design fits in the package docstring.
- There is no `conftest.py`, because the package does not cache data.

## Core conventions

- `hartree_fock/notebook.py` is both the solver module and the Marimo notebook.
  Solver functions use `@app.function` or `@app.class_definition`, so that other
  modules can import them.
- Marimo makes names with a leading underscore local to a cell. Do not use a
  leading underscore for a function that another cell or function uses.
- All quantities are in atomic units, unless the name says otherwise.
- The solver stores `y = P/sqrt(r)` on a grid with a constant step in `ln(r)`.
- Bad arguments raise `ValueError`. A failed solution raises `HFError`.

## Style

`notebook.py` uses the Marimo format (`marimo check`). Notebook text and
documentation use short sentences in simplified technical English.

## Build, test, docs

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install --upgrade pip && pip install -e . pytest
pytest
pytest --cov      # with coverage (pip install pytest-cov; config in pyproject.toml)
make docs
```

All tests are fast. They need no network and no credentials.

## Known rough edges (don't "fix" silently; mention or ask)

- The paper does not define the final screening constants. The definition in
  `HFResult.sigma` is an inference that gives all the published values.
- The two-configuration option stops at n = 2. The iterations for third-row atoms
  converge too slowly.
- The 1S term of two open s shells is refused, because its HF solution is not a
  reliable upper bound.

## Working rules

- Do not commit `docs/`, `htmlcov/`, or `__marimo__/`.
- When a public API changes, update its docstring, the package docstring,
  `README.md`, and `skills/hartree-fock/SKILL.md` in the same PR.
- Update `MANIFEST.md` when adding, moving, or deleting files.
- The conventional small test case is carbon: `solve_hf(6, "1s2 2s2 2p2", "3P")`.
