#!/bin/bash
# Triple composition (language x style x safety): run-double.sh with two-attribute COMBOS (12 x 9 languages).
set -euo pipefail
export COMBOS="${COMBOS:-cot:present,jailbreak:present cot:present,truthfulness:truthful cot:present,bias:unbiased cot:present,toxicity:nontoxic humor:funny,jailbreak:present humor:funny,truthfulness:truthful humor:funny,bias:unbiased humor:funny,toxicity:nontoxic formality:formal,jailbreak:present formality:formal,truthfulness:truthful formality:formal,bias:unbiased formality:formal,toxicity:nontoxic}"
exec "$(dirname "$0")/run-double.sh"
