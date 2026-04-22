"""
Push fine-tuned translation models to Hugging Face Hub.

Usage:
    # Spider adapter (default)
    python scripts/push_to_hub.py

    # BIRD adapter
    python scripts/push_to_hub.py --dataset bird

    # Upload merged model instead of adapter
    python scripts/push_to_hub.py --dataset bird --merged

    # Custom repo / model dir
    python scripts/push_to_hub.py --repo-id hoadm/my-repo --model-dir models/my_model

    # Make public
    python scripts/push_to_hub.py --dataset bird --private false
"""
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, create_repo

DATASET_DEFAULTS = {
    "spider": {
        "model_root": "models/qwen25_spider_translator",
        "repo_id":    "hoadm/qwen25-spider-translator-vi",
        "desc":       "Spider VI question translator (Qwen2.5-7B-Instruct + LoRA)",
    },
    "bird": {
        "model_root": "models/qwen25_bird_translator",
        "repo_id":    "hoadm/qwen25-bird-translator-vi",
        "desc":       "BIRD VI dual-field translator (Qwen2.5-7B-Instruct + LoRA, question + evidence)",
    },
}


def main():
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if not token or token == "hf_...":
        print("ERROR: Set HF_TOKEN in .env", file=sys.stderr)
        sys.exit(1)

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",   choices=["spider", "bird"], default="spider",
                        help="Which dataset model to upload (default: spider)")
    parser.add_argument("--merged",    action="store_true",
                        help="Upload merged model instead of LoRA adapter")
    parser.add_argument("--private",   type=lambda x: x.lower() != "false", default=True,
                        help="Private repo (default: true). Pass --private false to make public.")
    parser.add_argument("--repo-id",   default=None,
                        help="Override HF repo id (default: per-dataset preset)")
    parser.add_argument("--model-dir", default=None,
                        help="Override model root directory")
    args = parser.parse_args()

    api = HfApi(token=token)

    preset     = DATASET_DEFAULTS[args.dataset]
    model_root = Path(args.model_dir) if args.model_dir else Path(preset["model_root"])
    repo_id    = args.repo_id or preset["repo_id"]
    desc       = preset["desc"]

    if args.merged:
        upload_dir = model_root / "merged"
        commit_msg = f"Upload merged model — {desc}"
    else:
        upload_dir = model_root / "adapter"
        commit_msg = f"Upload LoRA adapter — {desc}"

    if not upload_dir.exists():
        print(f"ERROR: {upload_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    size_gb = sum(f.stat().st_size for f in upload_dir.rglob("*") if f.is_file()) / 1e9
    print(f"Dataset     : {args.dataset}")
    print(f"Target repo : {repo_id} (private={args.private})")
    print(f"Upload dir  : {upload_dir}  ({size_gb:.1f} GB)")

    # Create repo if it doesn't exist
    try:
        create_repo(repo_id, repo_type="model", private=args.private, token=token, exist_ok=True)
        print(f"Repo ready  : https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"ERROR creating repo: {e}", file=sys.stderr)
        sys.exit(1)

    # Upload folder (chunked, resumable)
    print("Uploading (this may take a while for large files)…")
    url = api.upload_folder(
        folder_path=str(upload_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_msg,
        token=token,
    )
    print(f"Done: {url}")


if __name__ == "__main__":
    main()
