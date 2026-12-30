"""Shared Kafka topic bootstrap and consumer metadata helpers."""
from __future__ import annotations

import logging
import os

from confluent_kafka import KafkaError, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic

logger = logging.getLogger(__name__)

ALL_TOPICS: tuple[str, ...] = (
    "raw-metrics",
    "raw-logs",
    "llm-telemetry",
    "anomaly-events",
    "guardrail-events",
    "correlated-incidents",
    "healing-actions",
    "dead-letter-queue",
)

# Refresh Kafka cluster metadata every 10s instead of librdkafka's 5-minute default
# so consumers never miss newly auto-created topics on cold boot.
DEFAULT_CONSUMER_METADATA_MAX_AGE_MS = int(os.getenv("KAFKA_METADATA_MAX_AGE_MS", "10000"))


def ensure_topics(
    broker: str,
    topics: tuple[str, ...] = ALL_TOPICS,
    *,
    num_partitions: int = 1,
    replication_factor: int = 1,
    timeout: float = 10.0,
) -> None:
    """Idempotently pre-create Kafka topics before consumers subscribe."""
    try:
        admin = AdminClient({"bootstrap.servers": broker})
        new_topics = [
            NewTopic(topic, num_partitions=num_partitions, replication_factor=replication_factor)
            for topic in topics
        ]
        futures = admin.create_topics(new_topics, operation_timeout=timeout)
        for topic, fut in futures.items():
            try:
                fut.result(timeout=timeout)
                logger.info(f"Created Kafka topic '{topic}'")
            except KafkaException as exc:
                err = exc.args[0] if exc.args else None
                if err is not None and err.code() == KafkaError.TOPIC_ALREADY_EXISTS:
                    continue
                logger.warning(f"Kafka topic '{topic}' creation skipped: {exc}")
    except (KafkaException, OSError, TimeoutError) as exc:
        logger.warning(f"Kafka topic bootstrap skipped ({exc}); continuing with broker auto-create")
