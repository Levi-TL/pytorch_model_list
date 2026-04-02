import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / 'models' / 'canine'
BASE = ROOT / 'decoupling_code'

@pytest.mark.pytorch
def test_modeling_file_exists():
    assert (BASE / 'modeling_canine.py').exists()
