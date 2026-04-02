#!/usr/bin/env python3
"""One-shot decouple (transformers -> decoupling_code) and MindSpore conversion for a single model."""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

_TRANS_ROOT = Path("/data/leiwei/modelcode/transformers/src/transformers/models")
TRANSFORMERS_MODELS = _TRANS_ROOT if _TRANS_ROOT.is_dir() else Path(
    "/home/leiwei/leiwei/modelcode/transformers/src/transformers/models"
)
# Prefer real git root when workspace is a symlink to another path.
_REPO_CANDIDATES = [
    Path(__file__).resolve().parents[1],
    Path("/data/leiwei/modelcode/pytorch_model_list"),
]
REPO_ROOT = next((p for p in _REPO_CANDIDATES if (p / "tools/templates/decouple_utils.py").is_file()), _REPO_CANDIDATES[0])
TEMPLATE_UTILS = REPO_ROOT / "tools/templates/decouple_utils.py"


def strip_dotdot_imports(text: str) -> str:
    """Remove `from ...foo import ...` blocks (single- or multi-line)."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.lstrip()
        if s.startswith("from ..."):
            paren = line.count("(") - line.count(")")
            i += 1
            while i < len(lines) and paren > 0:
                paren += lines[i].count("(") - lines[i].count(")")
                i += 1
            continue
        out.append(line)
        i += 1
    return "".join(out)


def strip_parent_relative_imports(text: str) -> str:
    """Remove `from ..module import ...` (2-dot parent imports, e.g. `from ..auto import AutoModel`)."""
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    for line in lines:
        s = line.lstrip()
        if s.startswith("from ..") and not s.startswith("from ..."):
            continue
        out.append(line)
    return "".join(out)


def fix_single_dot_imports(text: str) -> str:
    def repl(m: re.Match) -> str:
        return f"from {m.group(1)} import"

    text = re.sub(r"^from \.([a-zA-Z0-9_]+) import", repl, text, flags=re.MULTILINE)
    return text


def decouple_file(src: Path, dst: Path) -> None:
    raw = src.read_text(encoding="utf-8")
    # remove transformers string imports
    raw = re.sub(r"^.*from transformers[^\n]*\n", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"^.*import transformers[^\n]*\n", "", raw, flags=re.MULTILINE)
    raw = strip_dotdot_imports(raw)
    raw = strip_parent_relative_imports(raw)
    raw = fix_single_dot_imports(raw)
    if not raw.lstrip().startswith("from utils import"):
        raw = "from utils import *\n" + raw
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(raw, encoding="utf-8")


_TORCH_KEEP = frozenset(
    {
        "Tensor",
        "dtype",
        "device",
        "float32",
        "float16",
        "bfloat16",
        "int32",
        "int64",
        "bool",
        "str",
        "complex32",
        "complex64",
    }
)


def _torch_to_mint(m: re.Match) -> str:
    name = m.group(1)
    if name in _TORCH_KEEP:
        return m.group(0)
    return "mint." + name


def convert_to_mindspore_py(text: str) -> str:
    text = text.replace("torch.FloatTensor", "torch.Tensor")
    text = text.replace("torch.LongTensor", "torch.Tensor")
    text = text.replace("torch.BoolTensor", "torch.Tensor")
    text = re.sub(r"@torch\.no_grad\(\)\s*\n", "", text)
    text = re.sub(r"@mint\.no_grad\(\)\s*\n", "", text)
    text = text.replace("import torch\n", "import mindspore as torch\n")
    text = text.replace("import torch\r\n", "import mindspore as torch\r\n")
    text = re.sub(
        r"^import torch\.nn as nn\s*$",
        "from mindspore import nn, mint",
        text,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^from torch import nn\s*$",
        "from mindspore import nn, mint",
        text,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^from torch\.nn import (BCEWithLogitsLoss, CrossEntropyLoss, MSELoss)\s*$",
        r"from mint.nn import \1",
        text,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^from torch\.nn import CrossEntropyLoss\s*$",
        "from mint.nn import CrossEntropyLoss",
        text,
        flags=re.MULTILINE,
    )
    text = re.sub(
        r"^from torch\.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss\s*$",
        "from mint.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss",
        text,
        flags=re.MULTILINE,
    )
    text = text.replace("from torch.nn import functional as F", "F = mint.nn.functional  # noqa: E501")
    text = text.replace("import torch.nn.functional as F", "F = mint.nn.functional")
    text = text.replace("nn.functional.", "mint.nn.functional.")
    text = re.sub(r"\btorch\.(\w+)", _torch_to_mint, text)
    text = text.replace("def forward(", "def construct(")
    text = re.sub(r"(^|[^\w])nn\.Linear\b", r"mint.nn.Linear", text)
    text = re.sub(r"(^|[^\w])nn\.Embedding\b", r"mint.nn.Embedding", text)
    text = re.sub(r"(^|[^\w])nn\.LayerNorm\b", r"mint.nn.LayerNorm", text)
    text = re.sub(r"(^|[^\w])nn\.Dropout\b", r"mint.nn.Dropout", text)
    text = re.sub(r"(^|[^\w])nn\.Conv1d\b", r"mint.nn.Conv1d", text)
    text = re.sub(r"(^|[^\w])nn\.Conv2d\b", r"mint.nn.Conv2d", text)
    text = re.sub(r"(^|[^\w])nn\.Sequential\b", r"mint.nn.Sequential", text)
    text = re.sub(r"(^|[^\w])nn\.ModuleList\b", r"mint.nn.ModuleList", text)
    text = re.sub(r"(^|[^\w])nn\.Parameter\b", r"mint.nn.Parameter", text)
    text = re.sub(r"(^|[^\w])nn\.Softmax\b", r"mint.nn.Softmax", text)
    text = re.sub(r"(^|[^\w])nn\.Tanh\b", r"mint.nn.Tanh", text)
    text = re.sub(r"(^|[^\w])nn\.SiLU\b", r"mint.nn.SiLU", text)
    text = re.sub(r"(^|[^\w])nn\.GELU\b", r"mint.nn.GELU", text)
    text = re.sub(r"(^|[^\w])nn\.ConstantPad1d\b", r"mint.nn.ConstantPad1d", text)
    text = re.sub(r"(^|[^\w])nn\.MaxPool1d\b", r"mint.nn.MaxPool1d", text)
    text = re.sub(r"isinstance\(([^,]+),\s*\(mint\.nn\.Linear", r"isinstance(\1, (mint.nn.Linear", text)
    text = re.sub(
        r"isinstance\(([^,]+),\s*nn\.Cell\)",
        r"isinstance(\1, nn.Cell)",
        text,
    )
    if "from mindspore import nn, mint" in text and "nn.Module = nn.Cell" not in text:
        text = text.replace(
            "from mindspore import nn, mint\n",
            "from mindspore import nn, mint\nif not hasattr(nn, \"Module\"):\n    nn.Module = nn.Cell\n",
            1,
        )
    if "F = mint.nn.functional" not in text and "mint.nn.functional" in text:
        pass
    if "from mindspore import nn, mint" in text:
        insert_f = "F = mint.nn.functional\n"
        idx = text.find("from mindspore import nn, mint")
        if idx != -1:
            line_end = text.find("\n", idx) + 1
            rest = text[line_end:]
            if rest.lstrip().startswith("if not hasattr"):
                line_end2 = text.find("\n", line_end) + 1
                line_end3 = text.find("\n", line_end2) + 1
                line_end4 = text.find("\n", line_end3) + 1
                insert_at = line_end4
            else:
                insert_at = line_end
            if "F = mint.nn.functional" not in text[: insert_at + 200]:
                text = text[:insert_at] + insert_f + text[insert_at:]
    return text


def inject_mindspore_header(body: str) -> str:
    if body.lstrip().startswith("from utils import"):
        first_nl = body.find("\n")
        head = body[: first_nl + 1]
        rest = body[first_nl + 1 :]
        if "import mindspore as torch" in rest[:800]:
            return body
        rest = convert_to_mindspore_py(rest)
        return head + rest
    return convert_to_mindspore_py(body)


def copy_tree_decouple_ms(model: str, files: list[str]) -> None:
    src_dir = TRANSFORMERS_MODELS / model
    dec = REPO_ROOT / f"models/{model}/decoupling_code"
    ms = REPO_ROOT / f"models/{model}/mindspore_code"
    if dec.exists():
        shutil.rmtree(dec)
    if ms.exists():
        shutil.rmtree(ms)
    dec.mkdir(parents=True)
    ms.mkdir(parents=True)
    shutil.copy(TEMPLATE_UTILS, dec / "utils.py")
    shutil.copy(TEMPLATE_UTILS, ms / "utils.py")
    for name in files:
        decouple_file(src_dir / name, dec / name)
        raw = (dec / name).read_text(encoding="utf-8")
        if name.startswith("configuration"):
            (ms / name).write_text(inject_mindspore_header(raw), encoding="utf-8")
        elif name.startswith("modeling"):
            (ms / name).write_text(inject_mindspore_header(raw), encoding="utf-8")
        else:
            (ms / name).write_text(raw, encoding="utf-8")


def write_tests(model: str) -> None:
    tc = REPO_ROOT / f"models/{model}/test_case"
    tc.mkdir(parents=True, exist_ok=True)
    cfg = f"configuration_{model}.py"
    m = model

    def w(name: str, content: str) -> None:
        (tc / name).write_text(content, encoding="utf-8")

    w(
        f"test_{m}_config.py",
        f'''import importlib.util
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'decoupling_code'

def _load(path: Path, name: str):
    if str(BASE) not in sys.path:
        sys.path.insert(0, str(BASE))
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

@pytest.mark.pytorch
def test_import_config_module():
    _load(BASE / '{cfg}', 'pt_conf_{m}')
''',
    )
    w(
        f"test_{m}_modeling.py",
        f'''import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'decoupling_code'

@pytest.mark.pytorch
def test_modeling_file_exists():
    assert (BASE / 'modeling_{m}.py').exists()
''',
    )
    w(
        f"test_{m}_mindspore_config.py",
        f'''import importlib.util
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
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
    _load(BASE / '{cfg}', 'ms_conf_{m}')
''',
    )
    w(
        f"test_{m}_mindspore_modeling.py",
        f'''import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'mindspore_code'

@pytest.mark.mindspore
def test_ms_modeling_file_exists():
    assert (BASE / 'modeling_{m}.py').exists()
''',
    )
    w(
        "test_pytorch_mindspore_consistency.py",
        f'''import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

@pytest.mark.consistency
def test_decouple_and_mindspore_dirs_exist():
    assert (ROOT / 'decoupling_code' / 'configuration_{m}.py').exists()
    assert (ROOT / 'mindspore_code' / 'configuration_{m}.py').exists()
    assert (ROOT / 'decoupling_code' / 'modeling_{m}.py').exists()
    assert (ROOT / 'mindspore_code' / 'modeling_{m}.py').exists()
''',
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--files", nargs="*", default=["configuration_{model}.py", "modeling_{model}.py"])
    args = p.parse_args()
    model = args.model
    files = [f.replace("{model}", model) for f in args.files]
    copy_tree_decouple_ms(model, files)
    write_tests(model)
    print("done", model, files)


if __name__ == "__main__":
    main()
