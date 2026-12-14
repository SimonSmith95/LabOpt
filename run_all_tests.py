"""
run_all_tests.py
================
Runs the full test suite and prints a plain-text report.
No spinners. No colour. No congratulations.
Exit code 0 = all tests passed. Exit code 1 = one or more failures.

Usage:
    python run_all_tests.py
"""
from __future__ import annotations

import re
import subprocess
import sys
import time

# ── Test files to run, in order ───────────────────────────────────────────────
TEST_FILES = [
    ("Backend unit tests",          "test_backend.py"),
    ("Power-analysis unit tests",   "test_power_analysis.py"),
    ("Math regression tests",       "test_math_regressions.py"),
]

# ── Pytest flags ──────────────────────────────────────────────────────────────
PYTEST_FLAGS = [
    "-v",
    "--tb=short",
    "-p", "no:warnings",
    "--no-header",
]


def _run_suite(label: str, filepath: str) -> dict:
    cmd = [sys.executable, "-m", "pytest"] + PYTEST_FLAGS + [filepath]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    duration = time.monotonic() - t0

    passed = failed = errors = skipped = 0
    for line in proc.stdout.splitlines():
        line_l = line.lower()
        if " passed" in line_l or " failed" in line_l or " error" in line_l:
            for token, name in [
                (r"(\d+) passed",  "passed"),
                (r"(\d+) failed",  "failed"),
                (r"(\d+) error",   "errors"),
                (r"(\d+) skipped", "skipped"),
            ]:
                m = re.search(token, line_l)
                if m:
                    val = int(m.group(1))
                    if name == "passed":  passed  = val
                    if name == "failed":  failed  = val
                    if name == "errors":  errors  = val
                    if name == "skipped": skipped = val

    return {
        "label":      label,
        "filepath":   filepath,
        "passed":     passed,
        "failed":     failed,
        "errors":     errors,
        "skipped":    skipped,
        "returncode": proc.returncode,
        "duration_s": duration,
        "stdout":     proc.stdout,
        "stderr":     proc.stderr,
    }


SEP  = "=" * 72
SEP2 = "-" * 72


def main() -> int:
    print()
    print(SEP)
    print("  BHOP TEST RUNNER")
    print(SEP)
    print()

    results = []
    for label, filepath in TEST_FILES:
        print(f"Running: {label}  [{filepath}]")
        r = _run_suite(label, filepath)
        results.append(r)

        status = "PASS" if r["returncode"] == 0 else "FAIL"
        print(f"  -> {status}  "
              f"{r['passed']} passed  "
              f"{r['failed']} failed  "
              f"{r['errors']} errors  "
              f"{r['skipped']} skipped  "
              f"({r['duration_s']:.1f}s)")
        print()

    any_failure = any(r["returncode"] != 0 for r in results)

    if any_failure:
        print(SEP)
        print("  FAILURES -- FULL OUTPUT")
        print(SEP)
        for r in results:
            if r["returncode"] == 0:
                continue
            print()
            print(SEP2)
            print(f"  SUITE: {r['label']}  [{r['filepath']}]")
            print(SEP2)
            if r["stdout"].strip():
                print(r["stdout"])
            if r["stderr"].strip():
                print("--- stderr ---")
                print(r["stderr"])

    print(SEP)
    print("  SUMMARY")
    print(SEP)

    total_passed  = sum(r["passed"]  for r in results)
    total_failed  = sum(r["failed"]  for r in results)
    total_errors  = sum(r["errors"]  for r in results)
    total_skipped = sum(r["skipped"] for r in results)
    total_time    = sum(r["duration_s"] for r in results)

    for r in results:
        flag = "OK " if r["returncode"] == 0 else "ERR"
        print(f"  [{flag}]  {r['label']:<36}  "
              f"P:{r['passed']:>3}  F:{r['failed']:>3}  "
              f"E:{r['errors']:>2}  S:{r['skipped']:>2}")

    print(SEP2)
    print(f"  [TOT]  {'TOTAL':<36}  "
          f"P:{total_passed:>3}  F:{total_failed:>3}  "
          f"E:{total_errors:>2}  S:{total_skipped:>2}  "
          f"({total_time:.1f}s)")
    print(SEP)

    if any_failure:
        print()
        print(f"  RESULT: FAILED  "
              f"({total_failed} test(s) failed, {total_errors} error(s))")
        print()
        return 1
    else:
        print()
        print(f"  RESULT: ALL {total_passed} TESTS PASSED")
        print()
        return 0


if __name__ == "__main__":
    sys.exit(main())
