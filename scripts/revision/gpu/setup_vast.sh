#!/usr/bin/env bash
# One-time setup on a Vast.ai GPU container (CUDA ≥ 12.1, ≥ 40 GB VRAM recommended, ≥ 150 GB disk).
#   git clone <repo> && cd hitl-dataset-translation && bash scripts/revision/gpu/setup_vast.sh
# Needs .env with HF_TOKEN (Llama-3.1-8B-Instruct and CometKiwi are gated; licence must be accepted).
set -euo pipefail
cd "$(dirname "$0")/../../.."

[[ -f .env ]] || { echo "Create .env with HF_TOKEN=... first"; exit 1; }

# main env: training / inference / evaluation
python3 -m venv venv
. venv/bin/activate
pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cu121
pip install -q -r requirements.txt "transformers>=4.45,<5" trl peft bitsandbytes accelerate datasets \
    scipy sacrebleu unbabel-comet rank_bm25 statsmodels sentencepiece gdown sentence-transformers
deactivate

# MADLAD needs transformers<=4.47 (tied-weights behaviour) → separate env
python3 -m venv venv-madlad
. venv-madlad/bin/activate
pip install -q --upgrade pip
pip install -q torch --index-url https://download.pytorch.org/whl/cu121
pip install -q "transformers==4.47.1" sentencepiece accelerate tqdm python-dotenv
deactivate

. venv/bin/activate
bash scripts/setup_data.sh spider
bash scripts/setup_data.sh bird_dev
bash scripts/revision/download_external.sh
python - <<'PY'
import os
from dotenv import load_dotenv; load_dotenv(".env")
from huggingface_hub import hf_hub_download
t = os.getenv("HF_TOKEN")
for repo, f in [("meta-llama/Llama-3.1-8B-Instruct", "config.json"), ("Unbabel/wmt22-cometkiwi-da", "hparams.yaml")]:
    try:
        hf_hub_download(repo, f, token=t); print("access OK ", repo)
    except Exception as e:
        print("NO ACCESS", repo, type(e).__name__)
PY
huggingface-cli login --token "$(grep ^HF_TOKEN .env | cut -d= -f2)" >/dev/null 2>&1 || true
nvidia-smi
echo "setup done"
