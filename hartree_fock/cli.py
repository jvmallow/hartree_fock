"""Command line interface

See `hartree_fock` for the command syntax.

Examples
--------

    hartree_fock solve 6 "1s2 2s2 2p2" --term 3P

outputs

    Total energy  -37.688619 hartree
    Virial ratio  2.0000000
    Shell  Occupation  Energy (hartree)    Sigma  <r> (bohr)
    1s          2.000          -11.3255   0.4122      0.2684
    2s          2.000           -0.7056   2.2249      1.5893
    2p          2.000           -0.4333   3.0837      1.7145
"""

import sys
import argparse
import logging
import subprocess
import warnings
from pathlib import Path

import hartree_fock
from hartree_fock.notebook import solve_hf

_logger = logging.getLogger(__file__)

def _solve(args:argparse.Namespace) -> int:
    """Solve one atom and print the result"""
    result = solve_hf(args.Z,args.configuration,args.term,
        mixing=args.mixing,second_configuration=args.second)
    _logger.debug("converged in %d iterations",len(result.history))
    print(f"Total energy  {result.energy:.6f} hartree")
    print(f"Virial ratio  {result.virial:.7f}")
    if args.second:
        print(f"Weights       {result.weights[0]:.4f} {result.weights[1]:.4f}")
    print("Shell  Occupation  Energy (hartree)    Sigma  <r> (bohr)")
    for label,occupation,eps,sigma,radius in zip(result.labels,
            result.occupations,result.eps,result.sigma,result.r_mean):
        print(f"{label:<5s}  {occupation:10.3f}  {eps:16.4f}  {sigma:7.4f}  {radius:10.4f}")
    return 0

def _notebook(args:argparse.Namespace) -> int:
    """Open the notebook with marimo"""
    path = Path(__file__).with_name("notebook.py")
    command = [sys.executable,"-m","marimo","edit" if args.edit else "run",str(path)]
    _logger.debug("running %s",command)
    return subprocess.run(command,check=False).returncode

def main(argv:list[str]|None=None) -> int:
    """Command line entry point

    Arguments
    ---------

      - `argv`: command line arguments (default `sys.argv[1:]`)

    Returns
    -------

      - `int`: exit code (0 on success)
    """
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-d","--debug",action="store_true",help="enable debug logging and traceback on exceptions")
    common.add_argument("-w","--warning",action="store_true",help="enable warning messages from python")

    parser = argparse.ArgumentParser(prog="hartree_fock",
        epilog="See https://www.jvmallow.org/hartree_fock for full documentation.")
    parser.add_argument("--version",action="version",version=hartree_fock.__version__)
    commands = parser.add_subparsers(dest="command",required=True)

    solve = commands.add_parser("solve",parents=[common],help="solve one atom or ion")
    solve.add_argument("Z",type=int,help="nuclear charge")
    solve.add_argument("configuration",help="configuration, e.g., '1s2 2s2 2p2'")
    solve.add_argument("-t","--term",help="LS term, e.g., 3P (default is the configuration average)")
    solve.add_argument("-s","--second",action="store_true",help="add the configuration 2s2 -> 2p2")
    solve.add_argument("-m","--mixing",type=float,default=0.6,help="mixing of the output orbitals (default 0.6)")
    solve.set_defaults(call=_solve)

    notebook = commands.add_parser("notebook",parents=[common],help="open the Marimo notebook")
    notebook.add_argument("-e","--edit",action="store_true",help="open the notebook in the editor")
    notebook.set_defaults(call=_notebook)

    args = parser.parse_args(argv)
    if args.debug:
        _logger.setLevel(logging.DEBUG)
    logging.basicConfig(level=logging.WARNING)
    if not args.warning:
        warnings.simplefilter("ignore")

    try:
        return args.call(args)
    except Exception as err: # pylint: disable=broad-exception-caught
        if args.debug:
            raise
        print(f"ERROR [hartree_fock]: {err}",file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
