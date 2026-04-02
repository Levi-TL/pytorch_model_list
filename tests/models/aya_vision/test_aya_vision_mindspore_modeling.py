import sys
from pathlib import Path
import pytest
MODEL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(MODEL_DIR / 'mindspore_code'))

@pytest.mark.mindspore
def test_import_ms_modeling_module():
    __import__('modeling_aya_vision')
