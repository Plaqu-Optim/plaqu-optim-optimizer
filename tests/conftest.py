# Permet l'import de l'exemple métier depuis une installation editable.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
