#!/bin/bash
set -euo pipefail

HF_TOKEN=***
hf auth login --token $HF_TOKEN

# Runs the full pipeline for ONE model: run.sh (single-attribute: languages +
# behaviours, now including bias/toxicity) -> run-comp.sh (composition:
# language x behaviour, same set) -> run-knowledge.sh (MMLU retention) ->
# run-helpsteer.sh (HelpSteer generation quality, single + lang-compose) ->
# mech/run.sh (read-only mechanistic figures over everything the four stages
# above just produced -- direction similarity, contextual gates vs. constant
# alpha, pre/post-steering bounds, composition geometry; last because it reads
# the artefacts, doesn't train anything new).
#
# Deliberately does NOT loop over models itself, so it can be fired
# independently per GPU per model -- e.g. one Llama-3.1-8B-Instruct run on one
# GPU, one Llama-3.2-3B-Instruct run on another, launched as two separate
# invocations of this script:
#
#   MODEL=meta-llama/Llama-3.1-8B-Instruct ./run-all.sh    # GPU A
#   MODEL=meta-llama/Llama-3.2-3B-Instruct ./run-all.sh    # GPU B
#
# run-bbq-toxigen.sh is not part of this sequence: now that bias/toxicity are
# in run.sh/run-comp.sh's default BEHAVIORS/COMBOS, it's redundant for a full
# run -- keep using it standalone if you want just bias/toxicity without the
# rest of the sweep (e.g. to iterate on TOXIC_TEACHER quickly).
#
# Any env var run.sh/run-comp.sh/run-knowledge.sh/run-helpsteer.sh reads
# (LANGS, BEHAVIORS/COMBOS, JB_TEACHER, TOXIC_TEACHER, DISTILL_TEACHER, ...)
# can still be overridden here the same way, e.g.:
#   MODEL=... LANGS="de ja" BEHAVIORS="cot:present" ./run-all.sh
#
# Skip stages with SKIP_RUN=1 / SKIP_COMP=1 / SKIP_KNOWLEDGE=1 / SKIP_HELPSTEER=1
# / SKIP_MECH=1.

MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
SKIP_RUN="${SKIP_RUN:-0}"
SKIP_COMP="${SKIP_COMP:-0}"
# SKIP_KNOWLEDGE="${SKIP_KNOWLEDGE:-0}"
# SKIP_HELPSTEER="${SKIP_HELPSTEER:-0}"
SKIP_MECH="${SKIP_MECH:-0}"

echo "########## run-all.sh: $MODEL ##########"

if [ "$SKIP_RUN" != 1 ]; then
  echo "===== run.sh (single-attribute: languages + behaviours incl. bias/toxicity) ====="
  MODELS="$MODEL" ./run.sh
fi

if [ "$SKIP_COMP" != 1 ]; then
  echo "===== run-comp.sh (composition: language x behaviour, incl. bias/toxicity) ====="
  MODELS="$MODEL" ./run-comp.sh
fi

# if [ "$SKIP_KNOWLEDGE" != 1 ]; then
#   echo "===== run-knowledge.sh (MMLU knowledge retention) ====="
#   MODEL="$MODEL" ./run-knowledge.sh
# fi

# if [ "$SKIP_HELPSTEER" != 1 ]; then
#   echo "===== run-helpsteer.sh (HelpSteer generation quality, single + compose) ====="
#   MODEL="$MODEL" ./run-helpsteer.sh
# fi

if [ "$SKIP_MECH" != 1 ]; then
  echo "===== mech/run.sh (mechanistic figures, read-only) ====="
  MODEL="$MODEL" ./mech/run.sh
fi
