#!/usr/bin/env python3
"""
Test Suite Runner with Subprocess Isolation.

Runs all test modules in separate processes to prevent OpenMP runtime / thread mutex
conflicts between PyTorch and OpenCV on macOS (Error #179 / exit 139).
Ensures non-zero exit code if any test module fails or crashes.
"""

import glob
import os
import subprocess
import sys
import time


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    tests_dir = os.path.join(repo_root, "tests")
    test_files = sorted(glob.glob(os.path.join(tests_dir, "test_*.py")))

    if not test_files:
        print("ERROR: No test files found in tests/ directory!")
        sys.exit(1)

    print("=" * 75)
    print("  RUNNING VERIFIED TEST SUITE WITH SUBPROCESS ISOLATION")
    print(f"  Found {len(test_files)} test modules in {tests_dir}")
    print("=" * 75)

    env = os.environ.copy()
    env["PYTHONPATH"] = repo_root
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_NUM_THREADS"] = "1"

    passed_modules = []
    failed_modules = []
    total_start = time.time()

    for idx, test_file in enumerate(test_files, start=1):
        rel_path = os.path.relpath(test_file, repo_root)
        print(f"\n[{idx}/{len(test_files)}] Running: {rel_path} ...", flush=True)

        start_time = time.time()
        res = subprocess.run(
            [sys.executable, "-m", "unittest", rel_path],
            cwd=repo_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        elapsed = time.time() - start_time

        combined_output = (res.stdout + "\n" + res.stderr).strip()

        if res.returncode == 0:
            print(f"  --> PASSED ({elapsed:.2f}s)")
            passed_modules.append((rel_path, elapsed))
        else:
            print(f"  --> FAILED / CRASHED (exit code: {res.returncode}, {elapsed:.2f}s)")
            print("-" * 60)
            print(combined_output)
            print("-" * 60)
            failed_modules.append((rel_path, res.returncode, combined_output))

    total_time = time.time() - total_start

    print("\n" + "=" * 75)
    print("  TEST SUITE EXECUTION SUMMARY")
    print("=" * 75)
    print(f"  Total test modules run: {len(test_files)}")
    print(f"  Passed modules:        {len(passed_modules)}")
    print(f"  Failed/Crashed modules: {len(failed_modules)}")
    print(f"  Total wall time:       {total_time:.2f}s")
    print("=" * 75)

    if failed_modules:
        print("\nFAILURE DETAILS:")
        for mod, code, _ in failed_modules:
            print(f"  * {mod} (exit code: {code})")
        sys.exit(1)
    else:
        print("\nALL TEST MODULES PASSED SUCCESSFULLY! ✓\n")
        sys.exit(0)


if __name__ == "__main__":
    main()
