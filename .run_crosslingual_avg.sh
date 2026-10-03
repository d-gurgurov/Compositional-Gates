#!/bin/bash
set -euo pipefail
cd /fscratch/dgurgurov/comp-gates
python3 tables/ablations/make_crosslingual_avg.py
