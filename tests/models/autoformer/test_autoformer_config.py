import sys
from pathlib import Path
import pytest
MODEL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODEL_DIR / 'decoupling_code'))

@pytest.mark.pytorch
def test_import_config_module():
    __import__('configuration_autoformer')
