#!/usr/bin/env python3
"""批量执行 models/ 下各模型的测试用例，支持 PyTorch 全量或 MindSpore 全量，并输出测试报告。

用法:
  python tools/batch_run_tests.py --suite pytorch     # 仅跑 PyTorch 用例
  python tools/batch_run_tests.py --suite mindspore   # 仅跑 MindSpore 用例
  python tools/batch_run_tests.py --suite all         # 先 PyTorch 再 MindSpore（默认）
  python tools/batch_run_tests.py --report report.json
  python tools/batch_run_tests.py --models bert bart   # 只跑指定模型
  python tools/batch_run_tests.py --limit 3            # 只跑前 3 个模型（便于调试）
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

# 项目根目录
REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

# pytest 最后一行匹配: "13 passed in 1.23s" 或 "12 passed, 1 failed in 2.00s"
RE_PYTEST_SUMMARY = re.compile(
    r"(\d+) passed(?:, (\d+) failed)?(?:, (\d+) error(?:s)?)?(?:, (\d+) skipped)?.*(?: in ([\d.]+)s)?",
    re.IGNORECASE,
)


def get_model_dirs(limit: int | None = None, only: list[str] | None = None) -> list[str]:
    """发现 models/ 下所有带 test_case 的模型目录（按字母序）。"""
    if not MODELS_DIR.is_dir():
        return []
    dirs = []
    for p in sorted(MODELS_DIR.iterdir()):
        if not p.is_dir() or p.name.startswith("."):
            continue
        test_case = p / "test_case"
        if not test_case.is_dir():
            continue
        if not any(test_case.glob("test_*.py")):
            continue
        dirs.append(p.name)
    if only:
        only_set = set(only)
        dirs = [d for d in dirs if d in only_set]
    if limit is not None:
        dirs = dirs[:limit]
    return dirs


def run_pytest(
    test_path: Path,
    marker: str,
    timeout: int | None = 300,
) -> dict:
    """对单个 test_case 目录执行 pytest -m <marker>，返回统计与摘要。"""
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        str(test_path),
        "-m",
        marker,
        "-v",
        "--tb=short",
        "-q",
        "--no-header",
    ]
    start = time.perf_counter()
    try:
        result = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=(timeout + 60) if timeout else 3600,
        )
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - start
        return {
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": 0,
            "duration_sec": round(elapsed, 2),
            "exit_code": -1,
            "summary": "timeout",
            "stderr": "",
            "stdout": "",
        }
    elapsed = time.perf_counter() - start
    stdout = result.stdout or ""
    stderr = result.stderr or ""
    combined = stdout + "\n" + stderr
    # 解析最后几行中的 "X passed, Y failed in Zs"
    passed = failed = skipped = errors = 0
    for line in reversed(combined.strip().split("\n")):
        m = RE_PYTEST_SUMMARY.search(line)
        if m:
            g = m.groups()
            if g[0]:
                passed = int(g[0])
            if len(g) > 1 and g[1]:
                failed = int(g[1])
            if len(g) > 2 and g[2]:
                errors = int(g[2])
            if len(g) > 3 and g[3]:
                skipped = int(g[3])
            break
    summary = "passed" if result.returncode == 0 else "failed"
    return {
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "errors": errors,
        "duration_sec": round(elapsed, 2),
        "exit_code": result.returncode,
        "summary": summary,
        "stdout": stdout[-4000:] if len(stdout) > 4000 else stdout,
        "stderr": stderr[-2000:] if len(stderr) > 2000 else stderr,
    }


def run_suite(
    model_name: str,
    suite: str,
    timeout: int | None = 300,
) -> dict:
    """跑单个模型的指定套件（pytorch / mindspore）。"""
    test_path = MODELS_DIR / model_name / "test_case"
    if not test_path.is_dir():
        return {
            "model": model_name,
            "suite": suite,
            "error": "no test_case dir",
            "passed": 0,
            "failed": 0,
            "skipped": 0,
            "errors": 0,
            "duration_sec": 0,
            "exit_code": -1,
        }
    marker = "pytorch" if suite == "pytorch" else "mindspore"
    out = run_pytest(test_path, marker, timeout=timeout)
    out["model"] = model_name
    out["suite"] = suite
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="批量执行 models 下各模型测试，支持 PyTorch / MindSpore 全量，并输出报告。",
    )
    parser.add_argument(
        "--suite",
        choices=["pytorch", "mindspore", "all"],
        default="all",
        help="测试套件：pytorch 仅 PyTorch，mindspore 仅 MindSpore，all 两种都跑（默认）",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="只跑这些模型（默认跑全部）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="最多跑前 N 个模型（调试用）",
    )
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        help="报告输出路径（JSON）；若以 .json 结尾会额外写同名的 .md 摘要）",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="单次 pytest 超时秒数（默认 300）",
    )
    args = parser.parse_args()

    model_dirs = get_model_dirs(limit=args.limit, only=args.models)
    if not model_dirs:
        print("未发现任何带 test_case 的模型目录。")
        sys.exit(0)

    suites = ["pytorch", "mindspore"] if args.suite == "all" else [args.suite]
    results = []
    for model in model_dirs:
        for suite in suites:
            r = run_suite(model, suite, timeout=args.timeout)
            results.append(r)
            status = "ok" if r.get("exit_code") == 0 else "fail"
            duration = r.get("duration_sec", 0)
            p, f = r.get("passed", 0), r.get("failed", 0)
            print(f"  [{status}] {model} / {suite}: {p} passed, {f} failed ({duration}s)")

    # 汇总
    total_passed = sum(r.get("passed", 0) for r in results)
    total_failed = sum(r.get("failed", 0) for r in results)
    total_errors = sum(r.get("errors", 0) for r in results)
    failed_models = [r for r in results if r.get("exit_code") != 0]

    report = {
        "suite": args.suite,
        "models_run": model_dirs,
        "results": results,
        "summary": {
            "total_passed": total_passed,
            "total_failed": total_failed,
            "total_errors": total_errors,
            "failed_runs": [
                {"model": r["model"], "suite": r["suite"], "exit_code": r.get("exit_code")}
                for r in failed_models
            ],
        },
    }

    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        # 同目录写 .md 摘要
        md_path = report_path.with_suffix(".md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# 批量测试报告\n\n")
            f.write(f"- **套件**: {args.suite}\n")
            f.write(f"- **模型数**: {len(model_dirs)}\n")
            f.write(f"- **通过**: {total_passed}\n")
            f.write(f"- **失败**: {total_failed}\n")
            f.write(f"- **错误**: {total_errors}\n\n")
            f.write("## 各模型结果\n\n")
            f.write("| 模型 | 套件 | 通过 | 失败 | 耗时(s) | 状态 |\n")
            f.write("|------|------|------|------|--------|------|\n")
            for r in results:
                st = "通过" if r.get("exit_code") == 0 else "失败"
                f.write(
                    f"| {r['model']} | {r['suite']} | {r.get('passed',0)} | {r.get('failed',0)} | {r.get('duration_sec',0)} | {st} |\n"
                )
            if failed_models:
                f.write("\n## 失败项\n\n")
                for r in failed_models:
                    f.write(f"- **{r['model']} / {r['suite']}** (exit_code={r.get('exit_code')})\n")
        print(f"报告已写: {report_path}，{md_path}")

    print("\n--- 汇总 ---")
    print(f"通过: {total_passed}, 失败: {total_failed}, 错误: {total_errors}")
    if failed_models:
        print("失败运行:", [f"{r['model']}/{r['suite']}" for r in failed_models])
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
