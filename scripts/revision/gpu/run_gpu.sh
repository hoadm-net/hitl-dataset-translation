#!/usr/bin/env bash
# Ordered GPU job list for the revision (G2–G8, C19, C20). Each step writes a marker in
# logs/gpu/markers/ when it finishes; re-running the script skips finished steps, and every
# step itself resumes from its own JSONL/checkpoints. A failing step is logged and the
# script continues with steps that do not depend on it.
#   bash scripts/revision/gpu/run_gpu.sh            # all
#   ONLY="G3 G6" bash scripts/revision/gpu/run_gpu.sh
set -u
cd "$(dirname "$0")/../../.."
mkdir -p logs/gpu/markers
. venv/bin/activate
export TOKENIZERS_PARALLELISM=false

step() {  # step <id> <command...>
  local id="$1"; shift
  if [[ -n "${ONLY:-}" && " $ONLY " != *" ${id%%:*} "* ]]; then return 0; fi
  if [[ -f "logs/gpu/markers/$id" ]]; then echo "[skip] $id"; return 0; fi
  echo "=== $(date '+%F %T') START $id"
  if "$@" > "logs/gpu/${id//[:\/]/_}.log" 2>&1; then
    touch "logs/gpu/markers/$id"; echo "=== $(date '+%F %T') DONE  $id"
  else
    echo "=== $(date '+%F %T') FAIL  $id (see logs/gpu/${id//[:\/]/_}.log)"
  fi
}
S=scripts/revision/gpu/student.py
EV=scripts/revision/nl2sql_eval.py

# ── G2: MADLAD es/tr (separate env) ───────────────────────────────────────────
step G2:es venv-madlad/bin/python scripts/revision/gpu/madlad_ml.py --lang es
step G2:tr venv-madlad/bin/python scripts/revision/gpu/madlad_ml.py --lang tr

# ── G3: Qwen students es/tr × A/B (train, then translate dev + remaining train) ─
for L in es tr; do for V in B A; do
  step G3:train:$L$V python $S train --dataset spider --lang $L --base qwen \
       --corpus data/spider/multilingual/$L/corpus_$V.json --out models/revision/spider_${L}_qwen_$V
  step G3:trans:$L$V python $S translate --dataset spider --lang $L --base qwen \
       --adapter models/revision/spider_${L}_qwen_$V --targets dev remaining \
       --out-dir data/spider/multilingual/$L/oss/qwen_$V
done; done

# ── G5: CycleDistill-style students (no human seed) ───────────────────────────
step G5:train:spider python $S train --dataset spider --lang vi --base qwen \
     --corpus data/spider/multilingual/vi/corpus_e5_zeroshot.json --out models/revision/spider_vi_qwen_e5
step G5:trans:spider python $S translate --dataset spider --lang vi --base qwen \
     --adapter models/revision/spider_vi_qwen_e5 --targets dev --out-dir data/spider/multilingual/vi/oss/qwen_e5
step G5:train:bird python $S train --dataset bird --lang vi --base qwen \
     --corpus data/bird/revision/corpus_e5_zeroshot.json --out models/revision/bird_vi_qwen_e5
step G5:trans:bird python $S translate --dataset bird --lang vi --base qwen \
     --adapter models/revision/bird_vi_qwen_e5 --targets dev --out-dir data/bird/revision/oss/qwen_e5

# ── G4: Llama-3.1-8B students (vi, then es/tr B, then es/tr A) ────────────────
step G4:train:vi python $S train --dataset spider --lang vi --base llama \
     --corpus data/spider/merged/finetune_corpus.json --out models/revision/spider_vi_llama
step G4:trans:vi python $S translate --dataset spider --lang vi --base llama \
     --adapter models/revision/spider_vi_llama --targets dev --out-dir data/spider/multilingual/vi/oss/llama
for V in B A; do for L in es tr; do
  step G4:train:$L$V python $S train --dataset spider --lang $L --base llama \
       --corpus data/spider/multilingual/$L/corpus_$V.json --out models/revision/spider_${L}_llama_$V
  step G4:trans:$L$V python $S translate --dataset spider --lang $L --base llama \
       --adapter models/revision/spider_${L}_llama_$V --targets dev --out-dir data/spider/multilingual/$L/oss/llama_$V
done; done

# ── G6: Qwen2.5-Coder EA on every complete system ─────────────────────────────
step G6:spider_vi python $EV --backend qwen --dataset spider --lang vi --systems all
step G6:spider_es python $EV --backend qwen --dataset spider --lang es --systems all
step G6:spider_tr python $EV --backend qwen --dataset spider --lang tr --systems all
step G6:bird_vi   python $EV --backend qwen --dataset bird   --lang vi --systems all

# ── G7: open evaluator outside the Qwen family (Spider vi) ────────────────────
step G7:llama python $EV --backend qwen-other --model meta-llama/Llama-3.1-8B-Instruct --model-tag llama31_8b \
     --dataset spider --lang vi --systems en madlad r1 r2 r5 oss
# es/tr (exploratory, outside prereg-v1): same evaluator on the main systems of each language
for L in es tr; do
  step G7:llama_$L python $EV --backend qwen-other --model meta-llama/Llama-3.1-8B-Instruct --model-tag llama31_8b \
       --dataset spider --lang $L --systems en madlad r1 r2 r5_A r5_B oss_qwen_A oss_qwen_B oss_llama_A oss_llama_B human_A human_B
done

# ── G8: TAT-QA with Qwen2.5-7B-Instruct ───────────────────────────────────────
# Qwen2.5-Math-7B-Instruct ignores the answer-only prompt (long CoT, truncated at 64 new
# tokens), so the local backbone is the general instruct model with prompt/config unchanged.
step G8:qwen25_7b python scripts/revision/gpu/tatqa_local.py --model Qwen/Qwen2.5-7B-Instruct

# ── C19 / C20: back-translation similarity and COMET ─────────────────────────
step C19 python scripts/revision/gpu/btsim.py --device cuda
step C20 python scripts/revision/gpu/mt_metrics.py --metrics chrf comet cometkiwi

# ── package outputs for download ─────────────────────────────────────────────
tar czf revision_gpu_outputs.tgz results/revision data/spider/multilingual data/bird/revision logs/gpu \
    --exclude='*.safetensors' 2>/dev/null
echo "=== all steps attempted; outputs → revision_gpu_outputs.tgz"
ls logs/gpu/markers
