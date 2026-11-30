# lm_eval_rig is a self-contained tool with its own tests and dependencies (it needs lm-eval).
# Keep its tests out of indibench's own `pytest` run from the repository root; they still run
# when pytest is started from this folder: `cd lm_eval_rig && python -m pytest -q`.
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_cwd = os.path.abspath(os.getcwd())
if not (_cwd == _HERE or _cwd.startswith(_HERE + os.sep)):
    collect_ignore_glob = ["*"]
