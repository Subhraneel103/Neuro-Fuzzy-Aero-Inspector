"""Shared pytest configuration — adds ml/ and project root to sys.path."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ML_ROOT = PROJECT_ROOT / "ml"

for p in (str(ML_ROOT), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
