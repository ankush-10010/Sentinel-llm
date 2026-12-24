"""
MetricsEmitter — publishes real psutil metrics to Kafka `raw-metrics` topic every second.
Each service instance runs this as an asyncio background task.
"""
import asyncio
import json
import logging
import os
import time

import psutil
from confluent_kafka import KafkaException, Producer

logger = logging.getLogger(__name__)

KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
TOPIC = "raw-metrics"


class MetricsEmitter:
    def __init__(self, service_id: str):
        self.service_id = service_id
        self.producer = Producer(
            {
                "bootstrap.servers": KAFKA_BROKER,
                "client.id": f"metrics-producer-{service_id}",
                "acks": "1",          # wait for leader ack only (throughput vs durability tradeoff)
                "linger.ms": 5,       # micro-batching for efficiency
            }
        )
        # Track our own process specifically
        self.process = psutil.Process(os.getpid())

    async def start(self, interval: float = 1.0):
        """Emit one metric event per second to Kafka."""
        logger.info(f"MetricsEmitter started → topic={TOPIC}")
        while True:
            try:
                metric = self._collect()
                self.producer.produce(
                    topic=TOPIC,
                    key=self.service_id,
                    value=json.dumps(metric),
                    on_delivery=self._on_delivery,
                )
                self.producer.poll(0)   # non-blocking flush of callback queue
            except (KafkaException, BufferError, OSError, TypeError, ValueError, psutil.Error) as exc:
                logger.error(f"MetricsEmitter error: {exc}")

            await asyncio.sleep(interval)

    def _collect(self) -> dict:
        """Read real system + process metrics via psutil."""
        proc_cpu = self.process.cpu_percent(interval=None)
        proc_mem = self.process.memory_info()
        host_mem = psutil.virtual_memory()

        return {
            "service_id": self.service_id,
            "timestamp": time.time(),
            # Process-level
            "cpu_percent": proc_cpu,
            "memory_percent": self.process.memory_percent(),
            "memory_mb": proc_mem.rss / (1024 * 1024),
            "num_threads": self.process.num_threads(),
            # Host-level
            "host_cpu_percent": psutil.cpu_percent(interval=None),
            "host_memory_percent": host_mem.percent,
            "host_memory_available_mb": host_mem.available / (1024 * 1024),
        }

    @staticmethod
    def _on_delivery(err, msg):
        if err:
            logger.error(f"Kafka delivery failed: {err}")
