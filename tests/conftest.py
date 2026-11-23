"""Make the package in src/ importable when the tests run from a fresh clone."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
