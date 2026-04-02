import sys
from pathlib import Path
import pytest
MODEL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODEL_DIR / 'mindspore_code'))

@pytest.mark.mindspore
def test_import_ms_config_module():
    __import__('configuration_aya_vision')
