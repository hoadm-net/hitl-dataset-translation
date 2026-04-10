"""
Push fine-tuned translation model to Hugging Face Hub.

Usage:
    python scripts/push_to_hub.py                  # upload adapter only (665 MB)
    python scripts/push_to_hub.py --merged          # upload merged model (15 GB)
    python scripts/push_to_hub.py --private false   # make repo public
"""
import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, create_repo


def main():
    load_dotenv()
    token = os.getenv("HF_TOKEN")
    if not token or token == "hf_...":
        print("ERROR: Set HF_TOKEN in .env", file=sys.stderr)
        sys.exit(1)

    parser = argparse.ArgumentParser()
    parser.add_argument("--merged", action="store_true",
                        help="Upload merged model (15 GB) instead of adapter (665 MB)")
    parser.add_argument("--private", type=lambda x: x.lower() != "false", default=True,
                        help="Private repo (default: true). Pass --private false to make public.")
    parser.add_argument("--repo-id", default="hoadm/qwen25-spider-translator-vi",
                        help="HF repo id (default: hoadm/qwen25-spider-translator-vi)")
    args = parser.parse_args()

    api = HfApi(token=token)

    model_root = Path("models/qwen25_spider_translator")
    if args.merged:
        upload_dir = model_root / "merged"
        commit_msg = "Upload merged model (Qwen2.5-7B-Instruct + LoRA, VI NL-question translator)"
    else:
        upload_dir = model_root / "adapter"
        commit_msg = "Upload LoRA adapter (Qwen2.5-7B-Instruct, VI NL-question translator)"

    if not upload_dir.exists():
        print(f"ERROR: {upload_dir} does not exist", file=sys.stderr)
        sys.exit(1)

    repo_id = args.repo_id
    print(f"Target repo : {repo_id} (private={args.private})")
    print(f"Upload dir  : {upload_dir}  ({sum(f.stat().st_size for f in upload_dir.rglob('*') if f.is_file()) / 1e9:.1f} GB)")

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
