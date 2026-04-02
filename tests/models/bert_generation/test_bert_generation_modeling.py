import importlib.util
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[3] / 'models' / 'bert_generation'
BASE = ROOT / 'decoupling_code'
def _load(path: Path, name: str):
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@pytest.mark.pytorch
def test_import_modeling_module():
    _load(BASE / 'modeling_bert_generation.py', 'pt_model_bert_generation')
