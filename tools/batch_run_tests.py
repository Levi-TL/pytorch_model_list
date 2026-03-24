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
from typing import Any

# 项目根目录
REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"

# pytest 最后一行匹配: "13 passed in 1.23s" 或 "12 passed, 1 failed in 2.00s"
# 也匹配 "X collected, Y errors" 的情况
RE_PYTEST_SUMMARY = re.compile(
    r"(\d+) passed(?:, (\d+) failed)?(?:, (\d+) error(?:s)?)?(?:, (\d+) skipped)?.*(?: in ([\d.]+)s)?",
    re.IGNORECASE,
)

# 匹配收集错误: "ERROR models/clip/test_case/test_mindspore_modeling.py - ModuleNotFoundError"
RE_COLLECTION_ERROR = re.compile(
    r"ERROR\s+(\S+)\s*-\s*(.+)$",
    re.IGNORECASE,
)

# 匹配失败测试用例: "FAILED test_mindspore_modeling.py::TestClass::test_method - Error message"
RE_FAILED_TEST = re.compile(
    r"FAILED\s+(\S+)::([^\s-]+)(?:\s*-\s*(.+))?",
    re.IGNORECASE,
)

# 匹配测试收集信息: "X collected / Y deselected / Z selected"
RE_COLLECTED = re.compile(
    r"(\d+) collected",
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


def parse_failed_tests(output: str) -> list[dict[str, Any]]:
    """从 pytest 输出中解析失败的测试用例信息。"""
    failed_tests = []
    seen = set()

    for line in output.split("\n"):
        line = line.strip()
        if not line.startswith("FAILED"):
            continue

        m = RE_FAILED_TEST.match(line)
        if m:
            test_file = m.group(1)
            test_case = m.group(2)
            error_msg = m.group(3) or ""
            key = f"{test_file}::{test_case}"
            if key not in seen:
                seen.add(key)
                failed_tests.append({
                    "file": test_file,
                    "case": test_case,
                    "error": error_msg.strip() if error_msg else "",
                })

    return failed_tests


def parse_collection_errors(output: str) -> list[dict[str, Any]]:
    """从 pytest 输出中解析测试收集错误。"""
    errors = []
    seen = set()

    for line in output.split("\n"):
        line = line.strip()
        if not line.startswith("ERROR"):
            continue

        m = RE_COLLECTION_ERROR.match(line)
        if m:
            file_path = m.group(1)
            error_msg = m.group(2) or ""
            if file_path not in seen:
                seen.add(file_path)
                errors.append({
                    "file": file_path,
                    "error": error_msg.strip() if error_msg else "",
                })

    return errors


def extract_error_details(output: str, failed_tests: list[dict]) -> dict[str, str]:
    """从详细 traceback 中提取每个失败测试的详细错误信息。"""
    errors_detail = {}
    lines = output.split("\n")

    for failed in failed_tests:
        case_name = failed["case"]
        # 查找包含测试用例名的行，然后提取后续的错误信息
        for i, line in enumerate(lines):
            if case_name in line and "FAILED" in line:
                # 收集接下来的错误信息（直到下一个测试或空行）
                error_lines = []
                for j in range(i + 1, min(i + 20, len(lines))):
                    next_line = lines[j]
                    if next_line.strip() == "" or next_line.startswith("FAILED") or next_line.startswith("PASSED"):
                        break
                    error_lines.append(next_line)
                if error_lines:
                    errors_detail[case_name] = "\n".join(error_lines).strip()[:500]
                break

    return errors_detail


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
            "collected": 0,
            "duration_sec": round(elapsed, 2),
            "exit_code": -1,
            "summary": "timeout",
            "stderr": "",
            "stdout": "",
            "failed_tests": [],
            "collection_errors": [],
        }
    elapsed = time.perf_counter() - start
    stdout = result.stdout or ""
    stderr = result.stderr or ""
    combined = stdout + "\n" + stderr

    # 解析统计信息
    passed = failed = skipped = errors = collected = 0
    for line in reversed(combined.strip().split("\n")):
        # 解析测试通过/失败统计
        m = RE_PYTEST_SUMMARY.search(line)
        if m:
            g = m.groups()
            if g[0]:
                passed = int(g[0])
            if g[1]:  # failed
                failed = int(g[1])
            if g[2]:  # errors (test errors during execution)
                errors = int(g[2])
            if g[3]:  # skipped
                skipped = int(g[3])
            continue

        # 解析收集的测试数量
        m_collected = RE_COLLECTED.search(line)
        if m_collected:
            collected = int(m_collected.group(1))

    # 如果没有解析到 passed 但有 collected，可能是收集错误
    if passed == 0 and failed == 0 and collected == 0:
        # 尝试从 "X collected" 行获取
        for line in combined.split("\n"):
            m = RE_COLLECTED.search(line)
            if m:
                collected = int(m.group(1))
                break

    # 解析失败的测试用例
    failed_tests = parse_failed_tests(combined)

    # 解析收集错误
    collection_errors = parse_collection_errors(combined)

    # 收集错误也算作 errors
    if collection_errors:
        errors += len(collection_errors)

    # 提取详细错误信息
    error_details = extract_error_details(combined, failed_tests)
    for ft in failed_tests:
        if ft["case"] in error_details:
            ft["detail"] = error_details[ft["case"]]

    # 确定状态：如果有测试执行失败或收集错误，都算失败
    has_failures = failed > 0 or len(failed_tests) > 0 or len(collection_errors) > 0
    summary = "failed" if (result.returncode != 0 or has_failures) else "passed"

    return {
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "errors": errors,
        "collected": collected,
        "duration_sec": round(elapsed, 2),
        "exit_code": result.returncode,
        "summary": summary,
        "stdout": stdout[-4000:] if len(stdout) > 4000 else stdout,
        "stderr": stderr[-2000:] if len(stderr) > 2000 else stderr,
        "failed_tests": failed_tests,
        "collection_errors": collection_errors,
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
            "collected": 0,
            "duration_sec": 0,
            "exit_code": -1,
            "failed_tests": [],
            "collection_errors": [],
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
            status = "ok" if r.get("exit_code") == 0 and r.get("summary") == "passed" else "fail"
            duration = r.get("duration_sec", 0)
            p, f, e = r.get("passed", 0), r.get("failed", 0), r.get("errors", 0)
            c = r.get("collected", 0)
            # 显示收集的测试数量，如果有收集错误也显示
            collected_info = f", {c} collected" if c > 0 else ""
            errors_info = f", {e} errors" if e > 0 else ""
            print(f"  [{status}] {model} / {suite}: {p} passed, {f} failed{errors_info}{collected_info} ({duration}s)")

    # 汇总
    total_passed = sum(r.get("passed", 0) for r in results)
    total_failed = sum(r.get("failed", 0) for r in results)
    total_errors = sum(r.get("errors", 0) for r in results)
    total_collected = sum(r.get("collected", 0) for r in results)
    # 失败的模型：exit_code 不为0 或有失败的测试 或有收集错误
    failed_models = [
        r for r in results
        if r.get("exit_code") != 0
        or r.get("failed", 0) > 0
        or r.get("errors", 0) > 0
        or len(r.get("failed_tests", [])) > 0
        or len(r.get("collection_errors", [])) > 0
    ]

    report = {
        "suite": args.suite,
        "models_run": model_dirs,
        "results": results,
        "summary": {
            "total_passed": total_passed,
            "total_failed": total_failed,
            "total_errors": total_errors,
            "total_collected": total_collected,
            "failed_count": len(failed_models),
            "failed_runs": [
                {
                    "model": r["model"],
                    "suite": r["suite"],
                    "exit_code": r.get("exit_code"),
                    "passed": r.get("passed", 0),
                    "failed": r.get("failed", 0),
                    "errors": r.get("errors", 0),
                    "failed_tests_count": len(r.get("failed_tests", [])),
                    "collection_errors_count": len(r.get("collection_errors", [])),
                }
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
            f.write(f"- **测试收集总数**: {total_collected}\n")
            f.write(f"- **通过**: {total_passed}\n")
            f.write(f"- **失败**: {total_failed}\n")
            f.write(f"- **错误**: {total_errors}\n")
            f.write(f"- **失败模型数**: {len(failed_models)}\n\n")

            f.write("## 各模型结果\n\n")
            f.write("| 模型 | 套件 | 通过 | 失败 | 错误 | 收集 | 耗时(s) | 状态 |\n")
            f.write("|------|------|------|------|------|------|--------|------|\n")
            for r in results:
                has_failures = (
                    r.get("exit_code") != 0
                    or r.get("failed", 0) > 0
                    or r.get("errors", 0) > 0
                    or len(r.get("failed_tests", [])) > 0
                    or len(r.get("collection_errors", [])) > 0
                )
                st = "通过" if not has_failures else "失败"
                errors_count = r.get('errors', 0)
                errors_str = str(errors_count) if errors_count > 0 else "-"
                f.write(
                    f"| {r['model']} | {r['suite']} | {r.get('passed',0)} | {r.get('failed',0)} | {errors_str} | {r.get('collected',0)} | {r.get('duration_sec',0)} | {st} |\n"
                )

            if failed_models:
                f.write("\n## 失败用例汇总\n\n")
                for r in failed_models:
                    model, suite = r['model'], r['suite']
                    f.write(f"### {model} / {suite}\n\n")
                    f.write(f"- 通过: {r.get('passed', 0)}, 失败: {r.get('failed', 0)}, 错误: {r.get('errors', 0)}\n")
                    f.write(f"- exit_code: {r.get('exit_code')}\n\n")

                    # 失败的测试用例
                    failed_tests = r.get("failed_tests", [])
                    if failed_tests:
                        f.write("**失败的测试用例:**\n\n")
                        for ft in failed_tests:
                            f.write(f"- `{ft['file']}::{ft['case']}`\n")
                            if ft.get("error"):
                                f.write(f"  - 错误: {ft['error']}\n")
                            if ft.get("detail"):
                                detail = ft['detail'].replace('\n', '\n    ')
                                f.write(f"  - 详情: `{detail[:200]}`\n")
                        f.write("\n")

                    # 收集错误
                    collection_errors = r.get("collection_errors", [])
                    if collection_errors:
                        f.write("**收集错误:**\n\n")
                        for ce in collection_errors:
                            f.write(f"- `{ce['file']}`\n")
                            if ce.get("error"):
                                f.write(f"  - 错误: {ce['error']}\n")
                        f.write("\n")

        print(f"报告已写: {report_path}，{md_path}")

    # 控制台输出失败汇总
    print("\n--- 汇总 ---")
    print(f"测试收集: {total_collected}, 通过: {total_passed}, 失败: {total_failed}, 错误: {total_errors}")

    if failed_models:
        print(f"\n--- 失败模型 ({len(failed_models)}个) ---")
        for r in failed_models:
            model, suite = r['model'], r['suite']
            failed_count = r.get('failed', 0)
            error_count = r.get('errors', 0)
            ft_count = len(r.get('failed_tests', []))
            ce_count = len(r.get('collection_errors', []))

            details = []
            if failed_count > 0:
                details.append(f"{failed_count} failed")
            if error_count > 0:
                details.append(f"{error_count} errors")
            if ft_count > 0:
                details.append(f"{ft_count} failed_tests")
            if ce_count > 0:
                details.append(f"{ce_count} collection_errors")

            detail_str = f" ({', '.join(details)})" if details else ""
            print(f"  [FAIL] {model}/{suite}{detail_str}")

            # 输出失败的测试用例名称
            failed_tests = r.get("failed_tests", [])
            for ft in failed_tests[:5]:  # 最多显示5个
                print(f"    - {ft['case']}: {ft.get('error', 'unknown')[:60]}")
            if len(failed_tests) > 5:
                print(f"    ... 还有 {len(failed_tests) - 5} 个失败用例")

            # 输出收集错误
            collection_errors = r.get("collection_errors", [])
            for ce in collection_errors[:3]:  # 最多显示3个
                print(f"    [COLLECT ERROR] {ce['file']}: {ce.get('error', 'unknown')[:60]}")

        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
