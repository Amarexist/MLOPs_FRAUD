from __future__ import annotations

import argparse
import json
import time

import pandas as pd
from kafka import KafkaProducer

from src.features.feature_engineering import BASE_COLUMNS
from src.utils.helpers import get_logger, load_config, project_path


LOGGER = get_logger(__name__)


def build_producer(bootstrap_servers: str) -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda payload: json.dumps(payload).encode("utf-8"),
    )


def stream_transactions(
    config_path: str = "config/config.yaml",
    source_path: str | None = None,
    limit: int | None = None,
    interval_seconds: float | None = None,
) -> None:
    config = load_config(config_path)
    kafka_config = config["kafka"]
    data_config = config["data"]

    source = project_path(source_path or data_config["test_path"])
    frame = pd.read_csv(source)
    if limit is not None:
        frame = frame.head(limit)

    producer = build_producer(kafka_config["bootstrap_servers"])
    delay = interval_seconds if interval_seconds is not None else kafka_config["producer_interval_seconds"]

    try:
        for record in frame[BASE_COLUMNS].to_dict(orient="records"):
            producer.send(kafka_config["input_topic"], value=record)
            producer.flush()
            LOGGER.info("Published transaction for step=%s amount=%s", record["step"], record["amount"])
            time.sleep(delay)
    finally:
        producer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish transaction events into Kafka.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--source", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--interval", type=float, default=None)
    args = parser.parse_args()

    stream_transactions(
        config_path=args.config,
        source_path=args.source,
        limit=args.limit,
        interval_seconds=args.interval,
    )


if __name__ == "__main__":
    main()
