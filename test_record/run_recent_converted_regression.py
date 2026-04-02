#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path


MODELS = [
    "blip",
    "blip_2",
    "bloom",
    "bros",
    "camembert",
    "canine",
    "chameleon",
    "chinese_clip",
    "clap",
    "clip",
    "clipseg",
    "codegen",
    "cohere",
    "cohere2",
    "cohere2_vision",
    "colmodernvbert",
    "colpali",
    "colqwen2",
    "conditional_detr",
    "convbert",
    "convnextv2",
    "cpmant",
    "csm",
    "ctrl",
    "cvt",
    "cwm",
    "d_fine",
    "dab_detr",
    "dac",
    "data2vec",
    "dbrx",
    "deberta_v2",
    "decision_transformer",
    "deepseek_v2",
    "deepseek_v3",
    "deepseek_vl",
]

MARKERS = ["pytorch", "mindspore", "consistency"]
TIMEOUT_SEC = 180


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    report_path = repo / "test_record" / "recent_converted_full_regression.json"
    results: list[dict] = []

    for model in MODELS:
        tc = repo / "models" / model / "test_case"
        if not tc.is_dir():
            results.append({"model": model, "marker": "all", "status": "missing_test_case"})
            continue

        for marker in MARKERS:
            start = time.time()
            try:
                p = subprocess.run(
                    ["pytest", str(tc), "-m", marker, "-q"],
                    cwd=repo,
                    text=True,
                    capture_output=True,
                    timeout=TIMEOUT_SEC,
                )
                ok = p.returncode == 0
                tail = (p.stdout + p.stderr)[-2000:]
                exit_code = p.returncode
                status = "ok" if ok else "fail"
            except subprocess.TimeoutExpired as e:
                ok = False
                tail = (e.stdout or "")[-1000:] + "\n[TIMEOUT]\n" + (e.stderr or "")[-1000:]
                exit_code = -1
                status = "timeout"

            elapsed = round(time.time() - start, 2)
            rec = {
                "model": model,
                "marker": marker,
                "status": status,
                "ok": ok,
                "exit_code": exit_code,
                "duration_sec": elapsed,
                "tail": tail,
            }
            results.append(rec)
            print(f"[{status.upper()}] {model}/{marker} {elapsed}s", flush=True)

            # Incremental save to avoid losing progress.
            report_path.write_text(
                json.dumps({"models": MODELS, "results": results}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    failed_runs = [r for r in results if r.get("marker") != "all" and not r.get("ok", False)]
    missing = [r["model"] for r in results if r.get("status") == "missing_test_case"]
    out = {
        "models": MODELS,
        "results": results,
        "summary": {
            "total_runs": len([r for r in results if r.get("marker") != "all"]),
            "failed_runs_count": len(failed_runs),
            "failed_runs": failed_runs,
            "missing_models": missing,
        },
    }
    report_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"FAILED_RUNS={len(failed_runs)}")
    print(f"MISSING={len(missing)}")
    print(f"REPORT={report_path}")


if __name__ == "__main__":
    main()

