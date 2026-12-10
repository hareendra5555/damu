#!/bin/bash
# Downloads ~715 MB of public lung CT data for Damu into this folder. Safe to re-run.
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
./.venv/bin/python -m pip install --quiet --upgrade pip
./.venv/bin/python -m pip install --quiet idc-index
./.venv/bin/python get_data.py
