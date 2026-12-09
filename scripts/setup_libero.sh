#!/usr/bin/env bash
# Run in an activated, fresh Python 3.10 environment under Linux/WSL2.
# This script downloads upstream dependencies, never the reference steering repo.
set -euo pipefail
cd "$(dirname "$0")/.."
python -c 'import sys; assert sys.version_info[:2] == (3,10), "Use Python 3.10 for this compatibility profile"'
python -m pip install --upgrade pip 'setuptools<70' wheel
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-libero.txt
mkdir -p external
if [ ! -d external/LIBERO/.git ]; then
  git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git external/LIBERO
fi
# Optionally pin a known compatible commit supplied by the researcher.
if [ -n "${LIBERO_REVISION:-}" ]; then git -C external/LIBERO checkout "$LIBERO_REVISION"; fi
python -m pip install -e external/LIBERO --no-deps
python -m pip install -e . --no-deps
python -m pip check
printf 'LIBERO revision: '; git -C external/LIBERO rev-parse HEAD
python -m steering doctor
