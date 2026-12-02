"""Download and extract FusedChat and SalesBot benchmark datasets into data/external/."""

from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT_DIR / "data" / "external"


def main() -> None:
    EXT_DIR.mkdir(parents=True, exist_ok=True)

    fusedchat_dir = EXT_DIR / "FusedChat"
    if not fusedchat_dir.exists():
        print("[1/2] Cloning FusedChat from GitHub...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/tomyoung903/FusedChat.git", str(fusedchat_dir)],
            check=True,
        )
    else:
        print("[1/2] FusedChat already exists, skipping clone.")

    salesbot_dir = EXT_DIR / "SalesBot"
    if not salesbot_dir.exists():
        print("[2/2] Cloning SalesBot from GitHub...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/MiuLab/SalesBot.git", str(salesbot_dir)],
            check=True,
        )
    else:
        print("[2/2] SalesBot already exists, skipping clone.")

    zip_path = salesbot_dir / "dataset.zip"
    extracted_dir = salesbot_dir / "extracted"
    if zip_path.exists() and not extracted_dir.exists():
        print("Extracting SalesBot dataset.zip...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extracted_dir)

    print("External datasets ready under:", EXT_DIR)


if __name__ == "__main__":
    main()
