import os
import sys
import argparse
from loguru import logger
from log import setup_logger

# Initialize clean logging
setup_logger()

# Use mirror for stability if needed, or allow override
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# Enable fast hf_transfer
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

try:
    from huggingface_hub import snapshot_download
except ImportError:
    logger.error("huggingface-hub not found. Please ensure 'uv' is working correctly.")
    sys.exit(1)

def download_repo(repo_id, repo_type, save_path, token=None):
    logger.info(f"Mirror: {os.environ.get('HF_ENDPOINT')}")
    logger.info(f"Fast Transfer: {os.environ.get('HF_HUB_ENABLE_HF_TRANSFER')}")
    logger.info(f"Downloading {repo_type}: {repo_id}")
    logger.info(f"Save Path: {save_path}")

    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            local_dir=save_path,
            token=token
        )
    except Exception as e:
        logger.error(f"Download Failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HF Download Tool with uv support")
    parser.add_argument(
        "--repo_id", type=str, required=True, help="Repo ID (e.g. namespace/name)"
    )
    parser.add_argument(
        "--repo_type", type=str, default="model", choices=["model", "dataset"], help="Repo type"
    )
    parser.add_argument(
        "--save_path", type=str, required=True, help="Local save path"
    )
    parser.add_argument(
        "--token", type=str, help="HF Token"
    )
    parser.add_argument(
        "--endpoint", type=str, help="HF Endpoint (e.g. https://hf-mirror.com)"
    )

    args = parser.parse_args()

    if args.endpoint:
        os.environ["HF_ENDPOINT"] = args.endpoint
    
    # Ensure directory exists
    os.makedirs(args.save_path, exist_ok=True)
    download_repo(args.repo_id, args.repo_type, args.save_path, args.token)
