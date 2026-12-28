"""Make benchmark scripts import the checkout they live in, and record which code ran.

`python scripts/x.py` puts `scripts/` (not the repository root) on `sys.path`, so a
separately installed `microgen-llm` would otherwise be imported instead of the working
tree. Call `use_repo_checkout()` before importing `microgen`, and store
`code_provenance()` with every result.
"""

import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]


def use_repo_checkout() -> None:
    """Put this repository first on `sys.path` and fail if `microgen` resolves elsewhere."""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    import microgen

    location = Path(microgen.__file__).resolve()
    if REPO_ROOT not in location.parents:
        raise RuntimeError(
            f"`microgen` was imported from {location}, not from this checkout ({REPO_ROOT}). "
            "Uninstall the other copy or run in a fresh interpreter."
        )


def _git(*args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def code_provenance() -> Dict[str, object]:
    """Commit, dirty flag and module path of the `microgen` that produced a result."""
    import microgen

    status = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "microgen_file": str(Path(microgen.__file__).resolve()),
        "microgen_version": getattr(microgen, "__version__", None),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
    }
