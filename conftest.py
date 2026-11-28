"""
AegisLake™ – conftest.py
Adds src/ to sys.path so pytest can import modules directly (no install required).
"""
import sys
from pathlib import Path

# Insert src/ directory at the front of the path
SRC = Path(__file__).parent / "src"
ROOT = Path(__file__).parent
for p in (str(ROOT), str(SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

