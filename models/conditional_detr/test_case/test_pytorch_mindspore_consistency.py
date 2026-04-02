import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@pytest.mark.consistency
def test_decouple_and_mindspore_dirs_exist():
    assert (ROOT / 'decoupling_code' / 'configuration_conditional_detr.py').exists()
    assert (ROOT / 'mindspore_code' / 'configuration_conditional_detr.py').exists()
    assert (ROOT / 'decoupling_code' / 'modeling_conditional_detr.py').exists()
    assert (ROOT / 'mindspore_code' / 'modeling_conditional_detr.py').exists()
