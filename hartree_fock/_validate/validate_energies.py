"""Compare total energies with independent numerical Hartree-Fock results

Usage: python hartree_fock/_validate/validate_energies.py
"""

from hartree_fock import solve_hf

# (atom, Z, configuration, energy in hartree, source)
REFERENCES = [
    ("He",2,"1s2",-2.861679996,"arXiv:1810.11651"),
    ("Li+",3,"1s2",-7.236415201,"arXiv:1810.11651"),
    ("Be",4,"1s2 2s2",-14.573023168,"arXiv:1810.11651"),
    ("Ne",10,"1s2 2s2 2p6",-128.547098109,"arXiv:2202.00647"),
    ("Mg",12,"1s2 2s2 2p6 3s2",-199.614636425,"arXiv:2202.00647"),
    ("Ar",18,"1s2 2s2 2p6 3s2 3p6",-526.817512803,"arXiv:2202.00647"),
    ]

if __name__ == "__main__":
    print("| Atom | Energy (hartree) | Reference (hartree) | Error (hartree) | Source |")
    print("| ---- | ---------------- | ------------------- | --------------- | ------ |")
    for atom,charge,configuration,reference,source in REFERENCES:
        energy = solve_hf(charge,configuration).energy
        print(f"| {atom} | {energy:.7f} | {reference:.7f} | {energy-reference:+.1e} | {source} |")
