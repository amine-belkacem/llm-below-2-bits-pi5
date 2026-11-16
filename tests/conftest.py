import sys
from pathlib import Path

# Lets the test files import tests/helpers.py without making tests a package.
sys.path.insert(0, str(Path(__file__).parent))
