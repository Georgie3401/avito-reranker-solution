"""Central filesystem locations for the self-contained release project."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT/"runtime"
WORKROOT = RUNTIME/"work"
WORK = WORKROOT/"rerank"
CACHE = WORKROOT/"features"
WEIGHTS = ROOT/"weights"
SUBMISSION = ROOT/"submission"
BASIC = RUNTIME/"models"
