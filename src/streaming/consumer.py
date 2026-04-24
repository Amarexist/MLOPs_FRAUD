from __future__ import annotations

import argparse
import json
from pathlib import Path

from kafka import KafkaConsumer, KafkaProducer

from src.features.feature_engineering import BASE_COLUMNS
from src.inference.predict import FraudPredictor
from src.utils.helpers import get_logger, load_config, parent_directory


LOGGER = get_logger(__name__)


def build_consumer(bootstrap_servers: str, topic: str, group_id: str) -> KafkaConsumer:
    return KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
        auto_offset_reset="earliest",
        enable_auto_commit=True,
        value_deserializer=lambda payload: json.loads(payload.decode("utf-8")),
    )


def build_producer(bootstrap_servers: str) -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda payload: json.dumps(payload).encode("utf-8"),
    )


def append_log(log_path: Path, payload: dict[str, object]) -> None:
    with log_path.open("a", encoding="utf-8") as file_pointer:
        file_pointer.write(json.dumps(payload) + "\n")


def consume_predictions(config_path: str = "config/config.yaml", max_messages: int | None = None) -> None:
    config = load_config(config_path)
    kafka_config = config["kafka"]
    model_config = config["model"]

    predictor = FraudPredictor(config_path=config_path)
    consumer = build_consumer(
        kafka_config["bootstrap_servers"],
        kafka_config["input_topic"],
        kafka_config["consumer_group"],
    )
    producer = build_producer(kafka_config["bootstrap_servers"])
    log_path = parent_directory(model_config["live_predictions_path"])
    processed_messages = 0

    try:
        for message in consumer:
            transaction = {column: message.value[column] for column in BASE_COLUMNS}
            prediction = predictor.predict_record(transaction)
            payload = {
                "transaction": transaction,
                "fraud_probability": prediction["fraud_probability"],
                "fraud_prediction": prediction["fraud_prediction"],
            }
            producer.send(kafka_config["output_topic"], value=payload)
            producer.flush()
            append_log(log_path, payload)
            processed_messages += 1
            LOGGER.info(
                "Predicted step=%s amount=%s fraud_probability=%.4f",
                transaction["step"],
                transaction["amount"],
                prediction["fraud_probability"],
            )

            if max_messages is not None and processed_messages >= max_messages:
                break
    finally:
        consumer.close()
        producer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Consume Kafka transactions and emit fraud predictions.")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--max-messages", type=int, default=None)
    args = parser.parse_args()

    consume_predictions(config_path=args.config, max_messages=args.max_messages)


if __name__ == "__main__":
    main()
