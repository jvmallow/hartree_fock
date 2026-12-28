"""Test of the examples in the AI skill"""

import contextlib
import io
import re
from pathlib import Path

import pytest

SKILL = Path(__file__).parents[2]/"skills"/"hartree-fock"/"SKILL.md"
EXAMPLES = re.findall(r"```python\n(.*?)```",SKILL.read_text(encoding="utf-8"),re.S)

def test_examples_exist():
    """The skill has examples"""
    assert len(EXAMPLES) >= 4

@pytest.mark.parametrize("code",EXAMPLES)
def test_example_output(code):
    """Each example prints the output in its comments"""
    expected = [x[2:] for x in code.splitlines() if x.startswith("# ")]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(code,{}) # pylint: disable=exec-used
    assert expected and output.getvalue().splitlines() == expected
