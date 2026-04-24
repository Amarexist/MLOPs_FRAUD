from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests

from src.utils.helpers import get_logger, load_config, parent_directory


LOGGER = get_logger(__name__)


def download_csv(source_url: str, destination: Path, timeout: int = 60) -> Path:
    response = requests.get(source_url, timeout=timeout)
    response.raise_for_status()
    destination.write_bytes(response.content)
    return destination


def ingest_data(config_path: str = "config/config.yaml", force: bool = False, limit: int | None = None) -> Path:
    config = load_config(config_path)
    data_config = config["data"]
    raw_path = parent_directory(data_config["raw_path"])

    if raw_path.exists() and not force:
        LOGGER.info("Raw dataset already exists at %s", raw_path)
    else:
        LOGGER.info("Downloading dataset from GitHub: %s", data_config["source_url"])
        download_csv(data_config["source_url"], raw_path)

    if limit is not None:
        LOGGER.info("Applying row limit: %s", limit)
        frame = pd.read_csv(raw_path).head(limit)
        frame.to_csv(raw_path, index=False)

    LOGGER.info("Dataset stored at %s", raw_path)
    return raw_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the fraud dataset from GitHub.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    ingest_data(config_path=args.config, force=args.force, limit=args.limit)


if __name__ == "__main__":
    main()
