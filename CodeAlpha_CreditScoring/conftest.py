"""Make pytest collect this project's tests in isolation from siblings."""

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
