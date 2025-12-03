"""Test runner for vLLM Lite."""

import sys
import pytest


def run_unit_tests():
    """Run unit tests only (no integration tests)."""
    print("Running unit tests...")
    args = [
        "tests/test_block_manager.py",
        "tests/test_sequence.py",
        "tests/test_sampler.py",
        "tests/test_scheduler.py",
        "-v",
        "--tb=short"
    ]
    return pytest.main(args)


def run_integration_tests():
    """Run integration tests (may require GPU and model downloads)."""
    print("Running integration tests...")
    args = [
        "tests/test_integration.py",
        "-v",
        "--tb=short"
    ]
    return pytest.main(args)


def run_all_tests():
    """Run all tests."""
    print("Running all tests...")
    args = [
        "tests/",
        "-v",
        "--tb=short"
    ]
    return pytest.main(args)


def run_quick_tests():
    """Run quick tests (exclude slow integration tests)."""
    print("Running quick tests...")
    args = [
        "tests/",
        "-v",
        "--tb=short",
        "-m", "not slow"
    ]
    return pytest.main(args)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        test_type = sys.argv[1]
        if test_type == "unit":
            sys.exit(run_unit_tests())
        elif test_type == "integration":
            sys.exit(run_integration_tests())
        elif test_type == "quick":
            sys.exit(run_quick_tests())
        elif test_type == "all":
            sys.exit(run_all_tests())
        else:
            print(f"Unknown test type: {test_type}")
            print("Usage: python run_tests.py [unit|integration|quick|all]")
            sys.exit(1)
    else:
        # Default: run unit tests
        sys.exit(run_unit_tests())
