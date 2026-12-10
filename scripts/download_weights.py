"""Download the published, pinned V2 checkpoint. No GPU or dataset needed."""

import argparse
from pathlib import Path
from shutil import copyfile
import sys

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config
from src.checkpoint import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path(config.PUBLISHED_V2_CHECKPOINT))
    args = parser.parse_args()
    dest = args.dest
    if dest.exists():
        if sha256_file(dest) != config.HF_CHECKPOINT_SHA256:
            parser.error(f"{dest} already exists and differs from the published checkpoint.")
    else:
        downloaded = hf_hub_download(
            repo_id=config.HF_CHECKPOINT_REPO,
            repo_type="space",
            revision=config.HF_CHECKPOINT_REVISION,
            filename=config.HF_CHECKPOINT_FILENAME,
        )
        if sha256_file(downloaded) != config.HF_CHECKPOINT_SHA256:
            parser.error("Downloaded checkpoint did not match the published SHA-256.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        copyfile(downloaded, dest)
    print(f"Verified published V2 checkpoint: {dest}")


if __name__ == "__main__":
    main()
