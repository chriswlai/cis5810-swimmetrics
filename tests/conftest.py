"""Use the portable helper adapter before importing retained numerical tests."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from submission_runtime import load_science
load_science()
