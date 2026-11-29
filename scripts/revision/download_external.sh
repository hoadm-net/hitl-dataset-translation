#!/usr/bin/env bash
# Download external human translations used by the revision (P4) into data/external/.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p data/external
python - <<'PY'
import os
from dotenv import load_dotenv; load_dotenv(".env")
from huggingface_hub import hf_hub_download, snapshot_download
t = os.getenv("HF_TOKEN")
for ver in ["with_english_value", "with_original_value"]:
    for split in ["train", "dev", "tables"]:
        for l in ["en", "es", "vi"]:
            if ver == "with_original_value" and (split == "tables" or l == "en"):
                continue
            hf_hub_download("dreamerdeo/multispider", f"dataset/multispider/{ver}/{split}_{l}.json",
                            repo_type="dataset", local_dir="data/external/multispider", token=t)
snapshot_download("AliBugra/TURSpider", repo_type="dataset", local_dir="data/external/turspider_hf", token=t)
print("external data ready")
PY
