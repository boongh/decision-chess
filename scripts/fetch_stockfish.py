#!/usr/bin/env python3
"""Download the latest official Stockfish Linux x86-64 binary into .bin/stockfish."""

from __future__ import annotations

import json
import os
import platform
import shutil
import stat
import subprocess
import tarfile
import tempfile
import urllib.request
from pathlib import Path

RELEASE_API = "https://api.github.com/repos/official-stockfish/Stockfish/releases/latest"
ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = ROOT / ".bin"
TARGET = BIN_DIR / "stockfish"


def pick_linux_asset(assets: list[dict]) -> dict:
    arch = platform.machine().lower()
    if arch not in ("x86_64", "amd64"):
        raise RuntimeError(f"Unsupported architecture for auto-fetch: {arch}")

    # Prefer universal Linux x86-64 archive, then legacy ubuntu/avx2 builds.
    preferred_patterns = [
        "stockfish-linux-x86-64-universal.tar.gz",
        "stockfish-linux-x86-64-universal.tar",
        "stockfish-ubuntu-x86-64.tar",
        "stockfish-ubuntu-x86-64-avx2.tar",
        "stockfish-ubuntu-x86-64-modern.tar",
        "stockfish-ubuntu-x86-64-sse41-popcnt.tar",
    ]
    by_name = {a["name"]: a for a in assets}
    for name in preferred_patterns:
        if name in by_name:
            return by_name[name]

    for asset in assets:
        name = asset["name"].lower()
        if (
            ("linux" in name or "ubuntu" in name)
            and "x86-64" in name
            and name.endswith((".tar", ".tar.gz", ".tgz"))
        ):
            return asset

    available = ", ".join(a["name"] for a in assets)
    raise RuntimeError(f"Could not find a suitable Linux x86-64 asset. Available: {available}")


def find_stockfish_binary(extract_dir: Path) -> Path:
    candidates: list[Path] = []
    for path in extract_dir.rglob("*"):
        if not path.is_file():
            continue
        name = path.name.lower()
        if "stockfish" in name and not name.endswith((".txt", ".md", ".pdf", ".sh", ".tar", ".gz")):
            candidates.append(path)
    if not candidates:
        raise RuntimeError(f"No Stockfish binary found in {extract_dir}")
    # Largest file is the compiled engine binary (contains embedded NNUE networks).
    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates[0]


def verify_binary(binary_path: Path) -> str:
    proc = subprocess.run(
        [str(binary_path)],
        input="uci\nquit\n",
        text=True,
        capture_output=True,
        timeout=15,
        check=True,
    )
    id_line = ""
    min_elo = ""
    for line in proc.stdout.splitlines():
        if line.startswith("id name "):
            id_line = line.removeprefix("id name ").strip()
        if "name UCI_Elo " in line:
            min_elo = line.strip()
    if "uciok" not in proc.stdout:
        raise RuntimeError(f"Stockfish UCI check failed:\n{proc.stdout}\n{proc.stderr}")
    return f"{id_line} ({min_elo})" if min_elo else id_line


def main() -> None:
    if TARGET.exists() and os.access(TARGET, os.X_OK):
        info = verify_binary(TARGET)
        print(f"Stockfish already installed at {TARGET}: {info}")
        return

    req = urllib.request.Request(
        RELEASE_API,
        headers={"User-Agent": "decision-chess-fetch-stockfish"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    tag = release.get("tag_name", "unknown")
    asset = pick_linux_asset(release.get("assets", []))
    url = asset["browser_download_url"]
    print(f"Downloading {asset['name']} ({tag}) from {url} ...")

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        archive_path = tmp_path / asset["name"]
        dl_req = urllib.request.Request(
            url, headers={"User-Agent": "decision-chess-fetch-stockfish"}
        )
        with urllib.request.urlopen(dl_req, timeout=120) as resp, archive_path.open("wb") as out:
            shutil.copyfileobj(resp, out)

        extract_dir = tmp_path / "extracted"
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(extract_dir, filter="data")

        binary = find_stockfish_binary(extract_dir)
        shutil.copy2(binary, TARGET)
        TARGET.chmod(TARGET.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    info = verify_binary(TARGET)
    print(f"Installed Stockfish at {TARGET}: {info}")


if __name__ == "__main__":
    main()
