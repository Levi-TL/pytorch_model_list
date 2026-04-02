import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / 'models' / 'chinese_clip'
BASE = ROOT / 'decoupling_code'

@pytest.mark.pytorch
def test_modeling_file_exists():
    assert (BASE / 'modeling_chinese_clip.py').exists()
