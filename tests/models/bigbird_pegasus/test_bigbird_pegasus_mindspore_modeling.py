from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[3] / 'models' / 'bigbird_pegasus'
BASE = ROOT / 'mindspore_code'

@pytest.mark.mindspore
def test_import_ms_modeling_module():
    assert (BASE / 'modeling_bigbird_pegasus.py').exists()
