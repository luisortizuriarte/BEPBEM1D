# Project-Scoped Rules: BEPBEM1D

## Python Execution Environment
* When executing python commands, running tests (with pytest), or launching script drivers in this workspace, always use the explicit path to the Python executable in the `climdata` environment:
  `C:\Users\lortizur\AppData\Local\miniforge-pypy3\envs\climdata\python.exe`
* Do not use generic commands like `python` or `py` or `pytest` directly. Always prefix with the full path, for example:
  `C:\Users\lortizur\AppData\Local\miniforge-pypy3\envs\climdata\python.exe -m pytest tests/`
