"""Unit tests for Kafka topic pre-creation bootstrap helper."""
from unittest.mock import MagicMock, patch

from confluent_kafka import KafkaError, KafkaException

from pipeline.kafka_utils import (
    ALL_TOPICS,
    DEFAULT_CONSUMER_METADATA_MAX_AGE_MS,
    ensure_topics,
)


def test_ensure_topics_handles_created_and_already_exists():
    assert DEFAULT_CONSUMER_METADATA_MAX_AGE_MS == 10_000
    assert "llm-telemetry" in ALL_TOPICS
    assert "correlated-incidents" in ALL_TOPICS

    created_fut = MagicMock()
    created_fut.result.return_value = None

    exists_err = MagicMock()
    exists_err.code.return_value = KafkaError.TOPIC_ALREADY_EXISTS
    exists_fut = MagicMock()
    exists_fut.result.side_effect = KafkaException(exists_err)

    admin = MagicMock()
    admin.create_topics.return_value = {
        "raw-metrics": created_fut,
        "llm-telemetry": exists_fut,
    }

    with patch("pipeline.kafka_utils.AdminClient", return_value=admin):
        ensure_topics("kafka:29092", topics=("raw-metrics", "llm-telemetry"))

    admin.create_topics.assert_called_once()
    created_fut.result.assert_called_once()
    exists_fut.result.assert_called_once()


def test_ensure_topics_swallows_broker_unreachable():
    with patch("pipeline.kafka_utils.AdminClient", side_effect=OSError("broker down")):
        ensure_topics("kafka:29092", topics=("raw-metrics",))
