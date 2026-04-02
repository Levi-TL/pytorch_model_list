#!/usr/bin/env python3
from __future__ import annotations

import re
import shutil
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
TESTS_DIR = REPO_ROOT / "tests" / "models"


def rewrite_root_line(src_text: str, model: str) -> str:
    """
    Rewrite:
        ROOT = Path(__file__).resolve().parents[1]
    to:
        ROOT = Path(__file__).resolve().parents[3] / 'models' / '<model>'
    so tests can live under tests/models/<model>/.
    """
    new_root = f"ROOT = Path(__file__).resolve().parents[3] / 'models' / '{model}'"

    # Only rewrite if it matches the common pattern; otherwise leave untouched.
    pattern = r"^ROOT\s*=\s*Path\(__file__\)\.resolve\(\)\.parents\[\s*1\s*\]\s*$"
    if re.search(pattern, src_text, flags=re.MULTILINE):
        return re.sub(pattern, new_root, src_text, flags=re.MULTILINE, count=1)
    return src_text


def migrate_one_model(model_dir: Path) -> bool:
    model = model_dir.name
    src_tc = model_dir / "test_case"
    if not src_tc.is_dir():
        return False

    dst_tc = TESTS_DIR / model
    dst_tc.mkdir(parents=True, exist_ok=True)

    for p in sorted(src_tc.glob("*.py")):
        text = p.read_text(encoding="utf-8")
        text = rewrite_root_line(text, model)
        (dst_tc / p.name).write_text(text, encoding="utf-8")

    # Remove original test_case directory after successful copy
    shutil.rmtree(src_tc)
    return True


def main() -> None:
    if not MODELS_DIR.is_dir():
        raise SystemExit(f"models dir not found: {MODELS_DIR}")

    migrated = 0
    for model_dir in sorted(MODELS_DIR.iterdir()):
        if not model_dir.is_dir():
            continue
        if migrate_one_model(model_dir):
            migrated += 1

    print(f"migrated_models={migrated}")


if __name__ == "__main__":
    main()

