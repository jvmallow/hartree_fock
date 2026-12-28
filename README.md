[![Validation](https://github.com/jvmallow/hartree_fock/actions/workflows/validate.yaml/badge.svg)](https://github.com/jvmallow/hartree_fock/actions/workflows/validate.yaml)
[![Documentation](https://github.com/jvmallow/hartree_fock/actions/workflows/deploy-pages.yaml/badge.svg)](https://github.com/jvmallow/hartree_fock/actions/workflows/deploy-pages.yaml)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fwww.jvmallow.org%2Fhartree_fock%2Fcoverage%2Fbadge.json)](https://www.jvmallow.org/hartree_fock/coverage/)

Numerical Hartree-Fock solver and teaching notebook for atoms

`hartree_fock` calculates the orbitals, orbital energies, screening constants,
and total energy of an atom or ion from its nuclear charge, configuration, and
term. It implements the method in P. S. Bagus and J. V. Mallow, [Atomic
structure calculations without quantum mechanics: A project-based undergraduate
physics course](http://www.lajpe.org/mar26/20_1_03.pdf), *Lat. Am. J. Phys.
Educ.* 20(1), 1303 (2026). It is for students and teachers of atomic structure.

# Documentation

See https://www.jvmallow.org/hartree_fock

# Installation

Install using `pip` (Python 3.12):

    pip install git+https://github.com/jvmallow/hartree_fock

# Maintenance

## Update docs

    make docs

## Run tests

    pip install -e . pytest
    pytest

The tests need no credentials or downloads. See
[`hartree_fock/_test/README.md`](hartree_fock/_test/README.md).

## Test coverage

    pip install pytest-cov
    pytest --cov --cov-report=html   # report in htmlcov/

CI measures coverage on every push and pull request to `main` (job summary
and `coverage-report` artifact of the Validation workflow). The report for
`main` is published at https://www.jvmallow.org/hartree_fock/coverage/ and feeds
the Coverage badge above.

# AI skill

[`skills/hartree-fock`](skills/hartree-fock/SKILL.md) contains instructions for
AI agents that use this package. For Claude Code, copy the folder into
`~/.claude/skills/`, or into `.claude/skills/` for one project.

# Authors

Paul S. Bagus, Jeffry V. Mallow, and David P. Chassin

# Examples

## Notebook

    hartree_fock notebook          # run as an app
    hartree_fock notebook --edit   # open in the Marimo editor

## Command line

    hartree_fock solve 6 "1s2 2s2 2p2" --term 3P

outputs

    Total energy  -37.688619 hartree
    Virial ratio  2.0000000
    Shell  Occupation  Energy (hartree)    Sigma  <r> (bohr)
    1s          2.000          -11.3255   0.4122      0.2684
    2s          2.000           -0.7056   2.2249      1.5893
    2p          2.000           -0.4333   3.0837      1.7145

## Python

    from hartree_fock import solve_hf
    result = solve_hf(6, "1s2 2s2 2p2", "3P")
    print(f"{result.energy:.5f}")

outputs

    -37.68862
