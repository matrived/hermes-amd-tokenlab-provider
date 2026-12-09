"""Pytest bootstrap: run the plugin the way a ``hermes plugins install`` copy runs.

The suite imports Hermes core from a checkout (``HERMES_AGENT_REPO``, default
``~/.hermes/hermes-agent``) or from the active environment, and points ``HERMES_HOME`` at a
throwaway home with this plugin copied to ``plugins/amd-tokenlab-provider/``, before any Hermes
module is imported. Provider discovery then finds it exactly as it finds an installed plugin.
"""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import shutil
import sys
import tempfile

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
INSTALL_NAME = "amd-tokenlab-provider"

HERMES_AGENT_REPO = Path(
    os.environ.get("HERMES_AGENT_REPO") or Path.home() / ".hermes" / "hermes-agent"
).expanduser()
if HERMES_AGENT_REPO.is_dir() and str(HERMES_AGENT_REPO) not in sys.path:
    sys.path.insert(0, str(HERMES_AGENT_REPO))

_HOME = Path(tempfile.mkdtemp(prefix="amd-tokenlab-hermes-home-"))
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)
shutil.copytree(
    PLUGIN_ROOT,
    _HOME / "plugins" / INSTALL_NAME,
    ignore=shutil.ignore_patterns("tests", ".git", ".github", "__pycache__", ".pytest_cache"),
)
os.environ["HERMES_HOME"] = str(_HOME)
# Never let a real key or endpoint from the developer's shell reach a test.
for _var in ("AMD_TOKENLAB_API_KEY", "AMD_TOKENLAB_BASE_URL"):
    os.environ.pop(_var, None)
