import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / 'models' / 'cohere2_vision'
BASE = ROOT / 'mindspore_code'

@pytest.mark.mindspore
def test_ms_modeling_file_exists():
    assert (BASE / 'modeling_cohere2_vision.py').exists()
