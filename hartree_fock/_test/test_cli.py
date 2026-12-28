"""Tests of the command line interface"""

import pytest

from hartree_fock import main

def test_solve(capsys):
    """The command prints the energy"""
    assert main(["solve","6","1s2 2s2 2p2","-t","3P"]) == 0
    assert "-37.688619 hartree" in capsys.readouterr().out

def test_solve_second(capsys):
    """The command prints the weights"""
    assert main(["solve","6","1s2 2s2 2p2","-t","3P","-s"]) == 0
    assert "0.9888 -0.1490" in capsys.readouterr().out

def test_error(capsys):
    """An error gives one line and exit code 1"""
    assert main(["solve","6","2p7"]) == 1
    assert capsys.readouterr().err.startswith("ERROR [hartree_fock]:")

def test_debug():
    """The debug option raises the exception"""
    with pytest.raises(ValueError):
        main(["solve","6","2p7","--debug"])
