Validation
----------

## Total energies

Do the total energies agree with independent numerical Hartree-Fock results? To
run the validation:

	python hartree_fock/_validate/validate_energies.py

### Inputs

| Input | File | Basis |
| ----- | ---- | ----- |
| Reference energies | `validate_energies.py` | published numerical HF energies, in hartree |

### Procedure

1. Solve each closed-shell atom or ion with `solve_hf` and its default options.
2. Subtract the reference energy from the calculated energy.

### Results

Run on 2026-12-28, version 26.12.0:

| Atom | Energy (hartree) | Reference (hartree) | Error (hartree) | Source |
| ---- | ---------------- | ------------------- | --------------- | ------ |
| He | -2.8616800 | -2.8616800 | +5.0e-09 | arXiv:1810.11651 |
| Li+ | -7.2364152 | -7.2364152 | +7.7e-09 | arXiv:1810.11651 |
| Be | -14.5730232 | -14.5730232 | +9.9e-09 | arXiv:1810.11651 |
| Ne | -128.5470980 | -128.5470981 | +1.3e-07 | arXiv:2202.00647 |
| Mg | -199.6146363 | -199.6146364 | +1.7e-07 | arXiv:2202.00647 |
| Ar | -526.8175126 | -526.8175128 | +2.2e-07 | arXiv:2202.00647 |

The largest error is 2.2e-07 hartree. No pass/fail threshold is set.

### Known gaps

- The references include only closed shells. The tests compare the open-shell
  carbon results with the paper.

## References

1. [arXiv:1810.11651](https://arxiv.org/abs/1810.11651)
2. [arXiv:2202.00647](https://arxiv.org/abs/2202.00647)
3. P. S. Bagus and J. V. Mallow, *Lat. Am. J. Phys. Educ.* 20(1), 1303 (2026).
   http://www.lajpe.org/mar26/20_1_03.pdf
