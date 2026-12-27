"""Public runtime paths. The development service stays on the original host."""
from pathlib import Path
import sys

R = Path(__file__).resolve().parents[1]
envroot = Path(sys.prefix)
