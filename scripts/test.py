#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick test script for vLLM Lite.
Simplified version - just use pytest directly.
"""

import sys
import subprocess


def main():
    """Run pytest with common options."""
    print("=" * 60)
    print("Running vLLM Lite Tests")
    print("=" * 60)
    print()
    
    # Run pytest with verbose output
    cmd = ["pytest", "tests/", "-v", "--tb=short"]
    
    print(f"Command: {' '.join(cmd)}")
    print()
    
    result = subprocess.run(cmd)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
