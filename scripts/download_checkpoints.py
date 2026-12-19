"""Download official UETrack pretrained checkpoints from Hugging Face."""

import argparse
from pathlib import Path
import sys
import urllib.request

CHECKPOINTS = {
    "tiny": (
        "uetrack_tiny.tar",
        "https://huggingface.co/kangben258/UETrack/resolve/main/uetrack/checkpoints/uetrack_tiny.tar",
    ),
    "small": (
        "uetrack_small.tar",
        "https://huggingface.co/kangben258/UETrack/resolve/main/uetrack/checkpoints/uetrack_small.tar",
    ),
    "base": (
        "uetrack_base.tar",
        "https://huggingface.co/kangben258/UETrack/resolve/main/uetrack/checkpoints/uetrack_base.tar",
    ),
}


def download_checkpoint(variant: str, output_dir: Path) -> Path:
    """Download a pretrained UETrack checkpoint if not already present."""
    filename, url = CHECKPOINTS[variant]
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / filename

    if dest.exists() and dest.stat().st_size > 100 * 1024 * 1024:
        print(f"Checkpoint already exists: {dest}")
        return dest

    tmp = dest.with_suffix(".tmp")
    print(f"Downloading {filename} from {url} ...")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded * 100.0 / total_size
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        sys.stdout.write(f"\r  {pct:5.1f}% ({mb_done:,.1f} / {mb_total:,.1f} MB)")
        sys.stdout.flush()

    urllib.request.urlretrieve(url, tmp, reporthook=_progress)
    print()
    tmp.replace(dest)
    print(f"Saved checkpoint to: {dest}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download UETrack checkpoints.")
    parser.add_argument(
        "--variant",
        choices=list(CHECKPOINTS.keys()),
        default="tiny",
        help="Model variant to download (default: tiny)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "checkpoints",
        help="Directory to save checkpoint files",
    )
    args = parser.parse_args()
    download_checkpoint(args.variant, args.output_dir)


if __name__ == "__main__":
    main()
