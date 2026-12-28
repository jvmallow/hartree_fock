Testing
-------

From the repository root:

	python3.12 -m venv .venv
	. .venv/bin/activate
	python3 -m pip install --upgrade pip
	pip install -e . pytest
	pytest

Coverage (settings in `pyproject.toml` under `[tool.coverage.*]`):

	pip install pytest-cov
	pytest --cov --cov-report=term --cov-report=html   # report in htmlcov/

CI runs the tests with coverage. The report for `main` is published at
https://www.jvmallow.org/hartree_fock/coverage/. Coverage is informational.

The tests need no credentials, no downloads, and no environment variables. They
take some seconds.

Test files
----------

- `test_solver.py`: the carbon results in Tables II to IV of the paper, the
  invariants for H to Ar, and the error handling
- `test_cli.py`: the `solve` command and its errors
- `test_skill.py`: runs the examples in the AI skill and compares their output
- `test_notebook.py`: runs all cells of the notebook
