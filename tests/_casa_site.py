"""Point casatools at the measures data of ``.venv-alma``; import this before anything loads casatools.

The same condition and the same file as at the top of ``virgil_bridge.alma``, for test modules that need the setting at
import time. Importing the bridge there would make every test in the module rest on it in the trust scanner.
"""

import os
import pathlib

# casatools finds its measures data through this file, written by scripts/setup_external.sh alma
_site = pathlib.Path(__file__).resolve().parents[1] / ".venv-alma" / "casasiteconfig.py"
if "CASASITECONFIG" not in os.environ and _site.exists():
    os.environ["CASASITECONFIG"] = str(_site)
