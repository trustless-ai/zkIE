"""Historical compatibility entry for shared rotated numerical kernels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.rotated import *
