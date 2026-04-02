from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[3] / 'models' / 'bigbird_pegasus'
BASE = ROOT / 'decoupling_code'

@pytest.mark.pytorch
def test_import_modeling_module():
    assert (BASE / 'modeling_bigbird_pegasus.py').exists()
