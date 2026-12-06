#!/usr/bin/env bash
# prereg-v2 addendum, end to end (prereg/analysis_plan_v2.md). Needs: venv (setup_vast.sh), Spider
# databases (scripts/setup_data.sh spider), OPENROUTER_API_KEY in .env, one ≥ 24 GB GPU.
# Every step resumes; re-run the script after an interruption. Translation (API) is repeated up to
# 3 times so items skipped on transient errors are filled in.
#   bash scripts/revision/run_addendum.sh            # all
#   ONLY="translate" bash scripts/revision/run_addendum.sh   # one stage: checks translate ea llr analyse
set -u
cd "$(dirname "$0")/../.."
. venv/bin/activate
export TOKENIZERS_PARALLELISM=false
mkdir -p logs/addendum
run() { [[ -z "${ONLY:-}" || " $ONLY " == *" $1 "* ]]; }

if [[ "$(git tag -l prereg-v2)" != "prereg-v2" ]]; then
  echo "prereg-v2 tag missing — freeze the analysis plan before generating translations"; exit 1
fi

if run checks; then
  python scripts/revision/addendum_checks.py prompts > logs/addendum/check_prompts.log 2>&1 \
    || { echo "prompt check FAILED (logs/addendum/check_prompts.log)"; exit 1; }
  echo "prompt check ok"
fi

if run translate; then
  for i in 1 2 3; do
    bash scripts/revision/run_c13_batch.sh scripts/revision/batches/c13_addendum.txt 2>&1 | tee -a logs/addendum/translate.log
    [[ ${PIPESTATUS[0]} -eq 2 ]] && { echo "fatal API error — stopped"; exit 2; }
  done
  python scripts/revision/addendum_checks.py repro > logs/addendum/check_repro.log 2>&1
  tail -n 20 logs/addendum/check_repro.log
fi

SYS_vi="r1_neutral r2_neutral r3_neutral r5_neutral seed87 seed173"
SYS_A="r1_neutral r2_neutral r3_A_neutral r5_A_neutral seed87_A seed173_A"
if run ea; then
  for L in vi es tr; do
    S=$([[ $L == vi ]] && echo "$SYS_vi" || echo "$SYS_A")
    python scripts/revision/nl2sql_eval.py --backend qwen --dataset spider --lang $L --systems $S \
      2>&1 | grep -v "Warning\|warn(" | tee -a logs/addendum/ea_$L.log
  done
fi

if run llr; then
  python scripts/revision/c5b_llr_registry.py > logs/addendum/llr.log 2>&1 && echo "LLR done"
fi

if run analyse; then
  python scripts/revision/addendum_checks.py counts > logs/addendum/check_counts.log 2>&1 \
    && echo "counts ok (n = 1,034 everywhere)" || echo "counts check FAILED (logs/addendum/check_counts.log)"
  python scripts/revision/c31_addendum_analyze.py 2>&1 | tee logs/addendum/analyse.log
  python scripts/revision/c32_btsim_tests_ml.py > logs/addendum/c32.log 2>&1
  python scripts/revision/c30_gap_decomposition.py > logs/addendum/c30.log 2>&1
fi
echo "=== addendum done $(date '+%F %T')"
