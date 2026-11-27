#!/usr/bin/env python3
"""
Root-level evaluation script for GeoSeg / LoveDA boundary evaluation.
Delegates directly to tools/eval_boundary_loveda.py.
"""
import os
import sys

# Ensure repository root is in python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from tools.eval_boundary_loveda import main

if __name__ == "__main__":
    main()
