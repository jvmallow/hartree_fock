"""Tests of the Hartree-Fock solver"""

import numpy as np
import pytest

from hartree_fock import HFError, parse_configuration, solve_hf
from hartree_fock.notebook import ELEMENTS, GROUND

SIGMA = [0.3, 3.25, 3.25] # Table I of the paper

def _norms(result):
    """Overlap matrix of the radial functions"""
    weights = np.gradient(np.log(result.r))*result.r
    return (result.P*weights) @ result.P.T

def test_carbon_one_configuration():
    """Table II of the paper"""
    result = solve_hf(6,"1s2 2s2 2p2","3P",sigma=SIGMA)
    assert result.energy == pytest.approx(-37.6886,abs=6e-5)
    assert result.eps == pytest.approx([-11.326,-0.706,-0.433],abs=6e-4)
    assert result.sigma == pytest.approx([0.412,2.225,3.084],abs=6e-4)

def test_carbon_two_configurations():
    """Tables III and IV of the paper"""
    result = solve_hf(6,"1s2 2s2 2p2","3P",sigma=SIGMA,second_configuration=True)
    assert result.energy == pytest.approx(-37.7060,abs=6e-5)
    assert result.eps == pytest.approx([-11.316,-0.721,-0.445],abs=6e-4)
    assert result.sigma == pytest.approx([0.380,2.220,3.064],abs=6e-4)
    assert result.weights == pytest.approx([0.989,-0.149],abs=6e-4)
    assert result.occupations == pytest.approx([2.000,1.956,2.044],abs=6e-4)

def test_hydrogen_is_exact():
    """The exact energy of hydrogen is -1/2"""
    assert solve_hf(1,"1s1").energy == pytest.approx(-0.5,abs=1e-8)

@pytest.mark.parametrize("index",range(len(ELEMENTS)),ids=ELEMENTS)
def test_ground_states(index):
    """Each neutral atom converges and satisfies the invariants"""
    result = solve_hf(index+1,*GROUND[index])
    assert result.converged
    assert result.virial == pytest.approx(2,abs=1e-6)
    assert result.occupations.sum() == index+1
    overlap = _norms(result)
    for i,a in enumerate(result.shells):
        assert overlap[i,i] == pytest.approx(1,abs=1e-5)
        for j,b in enumerate(result.shells):
            if i != j and a.l == b.l:
                assert overlap[i,j] == pytest.approx(0,abs=1e-4)

@pytest.mark.parametrize("sigma",([0,0,0],[0.3,2,2],[2,5,5]))
def test_start_does_not_change_the_result(sigma):
    """The solution does not depend on the starting screening constants"""
    result = solve_hf(6,"1s2 2s2 2p2","3P",sigma=sigma)
    assert result.energy == pytest.approx(-37.688619,abs=1e-6)

def test_term_order():
    """Hund's rule: 3P is lower than 1D, and 1D is lower than 1S"""
    energy = [solve_hf(6,"1s2 2s2 2p2",x).energy for x in ("3P","1D","1S")]
    assert energy == sorted(energy)

@pytest.mark.parametrize("text",("","x","2p7","1p1","1s2 1s1"))
def test_bad_configuration(text):
    """A configuration that is not valid raises ValueError"""
    with pytest.raises(ValueError):
        parse_configuration(text)

@pytest.mark.parametrize("args,options",(
    ((0,"1s1"),{}),
    ((6,"1s2 2s2 2p2","4S"),{}),
    ((10,"1s2 2s2 2p6","3P"),{}),
    ((5,"1s2 2s2 2p1","2D"),{}),
    ((4,"1s2 2s1 2p1","3P"),{}),
    ((2,"1s1 2s1","1S"),{}),
    ((6,"1s2 2s2 2p2","3P"),{"mixing":0}),
    ((6,"1s2 2s2 2p2","3P"),{"sigma":[1]}),
    ((8,"1s2 2s2 2p4","3P"),{"second_configuration":True}),
    ((12,"1s2 2s2 2p6 3s2","1S"),{"second_configuration":True}),
    ))
def test_bad_arguments(args,options):
    """Arguments that are not valid raise ValueError"""
    with pytest.raises(ValueError):
        solve_hf(*args,**options)

def test_no_convergence():
    """Too few iterations raise HFError"""
    with pytest.raises(HFError):
        solve_hf(6,"1s2 2s2 2p2","3P",max_iterations=3)
