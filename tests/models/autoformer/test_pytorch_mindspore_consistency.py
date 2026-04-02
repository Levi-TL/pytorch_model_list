import sys
from pathlib import Path
import pytest
MODEL_DIR = Path(__file__).resolve().parent.parent
@pytest.mark.consistency
def test_placeholder_consistency():
    assert True
