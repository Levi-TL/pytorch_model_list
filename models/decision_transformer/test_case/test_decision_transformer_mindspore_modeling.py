import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'mindspore_code'

@pytest.mark.mindspore
def test_ms_modeling_file_exists():
    assert (BASE / 'modeling_decision_transformer.py').exists()
