"""Import the final numerical pipeline modules."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

def load_science():
    """Load processing code without running inference or reading research caches."""
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT))
    import trajectory_metrics
    import persistent_localization
    import stroke_periodicity
    return trajectory_metrics, persistent_localization, stroke_periodicity
