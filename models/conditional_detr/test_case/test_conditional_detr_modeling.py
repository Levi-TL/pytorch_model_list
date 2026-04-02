import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'decoupling_code'

@pytest.mark.pytorch
def test_modeling_file_exists():
    assert (BASE / 'modeling_conditional_detr.py').exists()
