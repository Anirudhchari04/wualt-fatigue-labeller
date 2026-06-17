"""Convenience test runner: run the pytest suite and print a clear verdict.

Usage
-----
    python scripts/run_tests.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

# Ensure emoji/UTF-8 output works even when stdout is redirected on Windows.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def main() -> int:
    """Run ``pytest tests/ -v`` and print a one-line PASS/FAIL summary."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tests_dir = os.path.join(repo_root, "tests")

    proc = subprocess.run(
        [sys.executable, "-m", "pytest", tests_dir, "-v"],
        cwd=repo_root,
        capture_output=True,
        text=True,
    )

    output = proc.stdout + proc.stderr
    print(output)

    passed = len(re.findall(r"PASSED", output))
    failed = len(re.findall(r"FAILED", output))

    print("-" * 78)
    print(f"Summary: {passed} passed, {failed} failed")
    if proc.returncode == 0 and failed == 0:
        print("\u2705 All tests passed - pipeline is ready")
    else:
        print(f"\u274c {failed} tests failed - check above")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
