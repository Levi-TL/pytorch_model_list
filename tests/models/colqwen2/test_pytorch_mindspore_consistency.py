import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / 'models' / 'colqwen2'
@pytest.mark.consistency
def test_decouple_and_mindspore_dirs_exist():
    assert (ROOT / 'decoupling_code' / 'configuration_colqwen2.py').exists()
    assert (ROOT / 'mindspore_code' / 'configuration_colqwen2.py').exists()
    assert (ROOT / 'decoupling_code' / 'modeling_colqwen2.py').exists()
    assert (ROOT / 'mindspore_code' / 'modeling_colqwen2.py').exists()
