#!/usr/bin/env bash
set -euo pipefail
python demo.py --epochs 3 --device cpu "$@"


