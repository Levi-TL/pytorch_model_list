# Copyright 2025 The Qwen Team, ZhipuAI Inc. team, and HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Test script for verifying all models can run independently."""

import subprocess
import sys
import os

def run_test_script(script_name):
    """Run a test script and return the result."""
    print(f"\n{'=' * 60}")
    print(f"Running {script_name}")
    print(f"{'=' * 60}")
    
    # Run the script
    result = subprocess.run(
        [sys.executable, script_name],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(__file__)
    )
    
    # Print output
    if result.stdout:
        print(result.stdout)
    
    # Print errors if any
    if result.stderr:
        print(f"ERRORS:\n{result.stderr}")
    
    return result.returncode

def main():
    """Main function to test all models."""
    print("Testing All Standalone Models")
    print(f"Python version: {sys.version}")
    print(f"Working directory: {os.path.dirname(__file__)}")
    
    # Test scripts to run
    test_scripts = [
        "test_glm4v.py",
        "test_qwen3_vl_moe.py"
    ]
    
    results = {}
    
    # Run all test scripts
    for script in test_scripts:
        if os.path.exists(script):
            return_code = run_test_script(script)
            results[script] = return_code
        else:
            print(f"\n❌ {script} not found!")
            results[script] = -1
    
    # Print summary
    print(f"\n{'=' * 60}")
    print("Test Results Summary")
    print(f"{'=' * 60}")
    
    all_passed = True
    for script, return_code in results.items():
        status = "✅ PASSED" if return_code == 0 else "❌ FAILED"
        print(f"{script}: {status}")
        if return_code != 0:
            all_passed = False
    
    print(f"\n{'=' * 60}")
    if all_passed:
        print("🎉 ALL MODELS TESTED SUCCESSFULLY!")
        print("All models can run independently without transformers dependency.")
    else:
        print("❌ SOME TESTS FAILED!")
        print("Check the output above for more details.")
    print(f"{'=' * 60}")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())
