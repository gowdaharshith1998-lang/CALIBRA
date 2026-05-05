from __future__ import annotations

import sys
from pathlib import Path


# Ensure repository root is on sys.path so `import benchmarks.*` works when
# running pytest from arbitrary working directories.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

