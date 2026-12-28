---
name: hartree-fock
description: Calculate atomic structure with the jvmallow/hartree_fock Python package (numerical Hartree-Fock). Use for total energies, orbital energies, radial functions, screening constants, mean radii, ionization energies, or term energies of atoms and ions, for the Bagus-Mallow Hartree-Fock course notebook, or for code that imports hartree_fock.
---

# Hartree-Fock calculations for atoms

`hartree_fock` solves the nonrelativistic numerical Hartree-Fock (HF) equations
for one atom or ion. Use it for each number. Do not write a different solver, and
do not give HF energies from memory.

The method is that of P. S. Bagus and J. V. Mallow, *Lat. Am. J. Phys. Educ.*
20(1), 1303 (2026): http://www.lajpe.org/mar26/20_1_03.pdf

## Install

The package needs Python 3.12. It is not on PyPI.

```bash
python3.12 -m venv .venv
.venv/bin/pip install git+https://github.com/jvmallow/hartree_fock
```

## Solve one atom

```python
from hartree_fock import solve_hf

carbon = solve_hf(6, "1s2 2s2 2p2", "3P")
print(f"{carbon.energy:.5f}")
# -37.68862
print([f"{x:.4f}" for x in carbon.eps])
# ['-11.3255', '-0.7056', '-0.4333']
```

The arguments are the nuclear charge, the configuration, and the LS term.

- Write each shell in full: `1s2 2s2 2p2`. Do not use `[He] 2s2 2p2`.
- The shells set the charge. Fewer electrons than `Z` make a positive ion.
- Energies are in hartree (27.2114 eV). Lengths are in bohr.

From a shell:

```bash
hartree_fock solve 6 "1s2 2s2 2p2" --term 3P
hartree_fock notebook          # course notebook as an app
hartree_fock notebook --edit   # course notebook in the Marimo editor
```

## Select the term

Always give the term when one applies. Without it, the result is the average
energy of the configuration, which is not the energy of a state.

| Open shells | Terms |
|---|---|
| none | `1S` |
| one electron or one hole in a shell | the one possible term: `2S`, `2P`, or `2D` |
| p2 or p4 | `3P`, `1D`, `1S` |
| p3 | `4S`, `2D`, `2P` |
| two open s shells | `3S` only |
| p2, p3, or p4 with other open shells | the term of the p shell; the coupling to the other shells is an average |
| all others, for example d6 or 2s1 2p1 | none: use no term, and report the result as an average |

For carbon, the average is -37.65970 hartree and the 3P energy is -37.68862
hartree. A term that does not apply raises `ValueError`.

## Read the result

`solve_hf` returns an `HFResult`. Arrays have one entry for each shell, in the
order of the configuration.

| Attribute | Contents |
|---|---|
| `energy`, `kinetic` | total and kinetic energy |
| `eps` | orbital energies |
| `r_mean` | mean radii |
| `sigma` | screening constants |
| `occupations`, `weights` | shell occupations and configuration weights |
| `r`, `P` | radial grid, and P(r) = r R(r) with one row for each shell |
| `labels`, `index("2p")` | shell names, and the position of a shell |
| `virial` | -V/T, which must be 2 |
| `history` | energy and largest orbital change for each iteration |

The grid has a constant step in ln(r). Integrate in ln(r), with dr = r d(ln r):

```python
import numpy as np
from hartree_fock import solve_hf

neon = solve_hf(10, "1s2 2s2 2p6", "1S")
P = neon.P[neon.index("2p")]
print(f"{np.trapezoid(P**2 * neon.r, np.log(neon.r)):.6f}")
# 1.000000
```

## Calculate an ionization energy

There are two methods. Koopmans' theorem uses the orbital energy of the atom.
The ΔSCF method subtracts the total energies of the atom and the ion. State which
method gave the result.

```python
from hartree_fock import solve_hf

atom = solve_hf(6, "1s2 2s2 2p2", "3P")
ion = solve_hf(6, "1s2 2s2 2p1", "2P")
koopmans = -atom.eps[atom.index("2p")] * 27.2114
delta_scf = (ion.energy - atom.energy) * 27.2114
print(f"{koopmans:.2f} eV, {delta_scf:.2f} eV")
# 11.79 eV, 10.79 eV
```

For a core electron, remove it from the core: `solve_hf(6, "1s1 2s2 2p2", "3P")`.

## Add the second configuration

`second_configuration=True` adds 2s2 → 2p2. It applies only when 2s is full, no
shell is above n = 2, and both configurations have the term. Be `1S`, B `2P`, and
C `3P`, `1D`, or `1S` are examples. N `4S` and O `3P` raise `ValueError`.

```python
from hartree_fock import solve_hf

carbon = solve_hf(6, "1s2 2s2 2p2", "3P", second_configuration=True)
print(f"{carbon.energy:.5f}", [f"{x:.3f}" for x in carbon.weights])
# -37.70598 ['0.989', '-0.149']
```

The sign of the second weight has no physical meaning.

## Correct a failure

- `ValueError`: an argument is not valid. The message gives the correct form or
  the possible terms.
- `HFError`: there is no solution to report. Never use a result from a run that
  did not converge. Do these steps:
  1. Make sure that the state is bound. For example, O²⁻ does not converge,
     because the free ion is not bound.
  2. Change `mixing` (default 0.6) to 0.3 or 0.8.
  3. Give starting screening constants, one for each shell:
     `sigma=[0.3, 3.25, 3.25]`.
  4. Increase `max_iterations` (default 200).

## Check and report the result

- Make sure that `virial` is 2 to about 1e-6.
- Say that the energies are HF energies. They do not include correlation, so they
  are not equal to measured energies.
- Say that the method is nonrelativistic. The error increases quickly with Z.
  The package does not have a Dirac-Fock method.
- `sigma` uses Z - <r>(hydrogen)/<r>. The paper does not define it. This
  definition is an inference that gives the values in the paper.
- Cite the paper.

Documentation: https://www.jvmallow.org/hartree_fock
