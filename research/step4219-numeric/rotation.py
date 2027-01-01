"""Historical compatibility entry; source pins in old reports remain authoritative."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.orthogonal import *
