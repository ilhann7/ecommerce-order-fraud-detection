import sys

from confluent_kafka import KafkaException
from confluent_kafka.admin import AdminClient


def ensure_reachable(bootstrap: str, timeout: float = 10.0) -> None:
    try:
        AdminClient({"bootstrap.servers": bootstrap, "log_level": 0}).list_topics(timeout=timeout)
    except KafkaException as e:
        print(f"Kafka'ya bağlanılamadı ({bootstrap}): {e}", file=sys.stderr)
        sys.exit(1)
