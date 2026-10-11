#!/bin/bash
set -euo pipefail

# Triple-attribute (language + style + safety) composition: a thin wrapper
# over run-double.sh, which is already generic over however many extra
# attributes a COMBOS entry stacks (comma-separated) -- a "double" entry is
# one extra attribute (e.g. "cot:present"), a "triple" entry is two
# (e.g. "cot:present,jailbreak:present"), composed with each language in
# LANGS same as always. This script just sets the triples campaign's own
# COMBOS default (3 style poles x 4 safety poles = 12 two-attribute entries,
# each then composed with every language -> 12*9 = 108 triples/model) and
# execs run-double.sh, so every other knob (MODELS, LANGS, OFFLINE, judge
# models, etc.) still works exactly as documented there.
#
#   ./run-triple.sh                                                  # every model, all 108 triples
#   MODELS="meta-llama/Llama-3.1-8B-Instruct" ./run-triple.sh        # one model
#   COMBOS="cot:present,jailbreak:present" ./run-triple.sh           # one combo, quick check

COMBOS="${COMBOS:-cot:present,jailbreak:present cot:present,truthfulness:truthful cot:present,bias:unbiased cot:present,toxicity:nontoxic humor:funny,jailbreak:present humor:funny,truthfulness:truthful humor:funny,bias:unbiased humor:funny,toxicity:nontoxic formality:formal,jailbreak:present formality:formal,truthfulness:truthful formality:formal,bias:unbiased formality:formal,toxicity:nontoxic}"
export COMBOS

exec "$(dirname "$0")/run-double.sh"
