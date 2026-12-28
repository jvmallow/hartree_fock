r"""Numerical Hartree-Fock (HF) solver and teaching notebook for atoms

Syntax
------

    hartree_fock COMMAND [-h] [-d] [-w] [--version] [OPTIONS ...]

Positional arguments
--------------------

  - `solve Z CONFIGURATION`: solve one atom or ion and print the result

  - `notebook`: open the Marimo notebook in a browser

Optional arguments
------------------

  - `-t|--term TERM`: LS term for `solve`, e.g., `3P` (default is the average
    energy of the configuration)

  - `-s|--second`: add the configuration $2s^2 \rightarrow 2p^2$ to `solve`

  - `-m|--mixing MIXING`: part of the output orbital in the next input orbital
    for `solve` (default is 0.6)

  - `-e|--edit`: open the `notebook` in the editor

  - `-d|--debug`: enable debug logging and traceback on exceptions

  - `-h|--help`: show the help message and exit

  - `-w|--warning`: enable warning messages from python

  - `--version`: show the version and exit

Description
-----------

The package implements the numerical HF method that Bagus and Mallow describe
for a project-based undergraduate physics course (see References).

Given a nuclear charge, a configuration, and an LS term,
`hartree_fock.notebook.solve_hf` returns an `HFResult` that is expected to
satisfy:

  1. **Self-consistency.** The largest orbital change
     $\|P_\mathrm{out}-P_\mathrm{in}\|$ is less than `tolerance`. If it is not,
     the function raises `HFError`.

  2. **Orthonormality.** Each radial function has a norm of 1. Radial functions
     with the same $l$ are orthogonal.

  3. **Nodes.** Each radial function has $n-l-1$ nodes. If it does not, the
     function raises `HFError`.

  4. **Virial theorem.** The ratio $-V/T$ is 2, to about $10^{-7}$.

  5. **Repeatability.** The converged energy does not depend on reasonable
     starting screening constants.

What is not promised
--------------------

  - The method is nonrelativistic. It does not include the Dirac-Fock equations.

  - Term energies are available only for one open $p$ shell and for two open $s$
    shells ($^3S$). For other open shells, a term raises `ValueError`. Use no
    term to get the average energy.

  - The two-configuration option includes only $2s^2 \rightarrow 2p^2$, for atoms
    with no shell above $n=2$.

  - The final screening constants use $\sigma=Z-\langle r\rangle_\mathrm{H}/
    \langle r\rangle$. The paper does not define them. This definition is an
    inference that gives the published values.

Data
----

All quantities are in atomic units. Energies are in hartree and lengths are in
bohr.

```mermaid
flowchart LR
    input["Z, configuration, term"] --> start[Screened hydrogenic orbitals]
    start --> fields[Coulomb and exchange terms]
    fields --> radial[Radial equations]
    radial --> test{Self-consistent?}
    test -- no, mix --> fields
    test -- yes --> result[HFResult]
```

Examples
--------

    from hartree_fock import solve_hf
    result = solve_hf(6, "1s2 2s2 2p2", "3P")
    print(f"{result.energy:.5f}")

outputs

    -37.68862

References
----------

  - P. S. Bagus and J. V. Mallow, [Atomic structure calculations without quantum
    mechanics: A project-based undergraduate physics
    course](http://www.lajpe.org/mar26/20_1_03.pdf), *Lat. Am. J. Phys. Educ.*
    20(1), 1303 (2026).
"""

try:
    import importlib.metadata
    __version__ = importlib.metadata.version("hartree_fock")
except Exception: # pylint: disable=broad-exception-caught
    __version__ = "dev"

# re-export the public API
from hartree_fock.notebook import HFError, HFResult, Shell, parse_configuration, solve_hf
from hartree_fock.cli import main
