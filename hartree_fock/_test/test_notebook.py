"""Test of the notebook"""

from hartree_fock.notebook import app

def test_notebook_runs():
    """All notebook cells run without an exception"""
    _,definitions = app.run()
    assert round(definitions["carbon"].energy,4) == -37.6886
