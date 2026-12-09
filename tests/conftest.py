import sys
from pathlib import Path

# The analysis scripts import each other by module name (scripts/ is not a package).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
