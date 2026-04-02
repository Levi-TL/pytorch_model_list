import importlib.util
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[3] / 'models' / 'blenderbot_small'
BASE = ROOT / 'mindspore_code'

def _load(path: Path, name: str):
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@pytest.mark.mindspore
def test_import_ms_config_module():
    _load(BASE / 'configuration_blenderbot_small.py', 'ms_conf_blenderbot_small')
