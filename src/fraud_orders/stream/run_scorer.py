import argparse
import json
import uuid
from datetime import date
from pathlib import Path

import pandas as pd

from fraud_orders.stream.kafka_util import ensure_reachable


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="orders konusunu tüketir, üç modelin skorlarını scores konusuna yazar.")
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--orders", type=Path, required=True)
    ap.add_argument("--in-topic", default="orders")
    ap.add_argument("--out-topic", default="scores")
    ap.add_argument("--warmup-end", type=date.fromisoformat, default=date(2018, 5, 1))
    ap.add_argument("--connect-timeout", type=float, default=10.0)
    args = ap.parse_args(argv)

    ensure_reachable(args.bootstrap, args.connect_timeout)

    from confluent_kafka import Consumer, Producer

    from fraud_orders.models import load_models
    from fraud_orders.stream.messages import decode_order
    from fraud_orders.stream.scorer import Scorer

    orders = pd.read_parquet(args.orders)
    warmup = orders[orders.ts < pd.Timestamp(args.warmup_end)].sort_values(["ts", "order_id"], kind="stable")
    scorer = Scorer(load_models(args.models), warmup.to_dict("records"))
    print(f"Isınma: {scorer.warmed} sipariş. Dinleniyor: {args.in_topic} -> {args.out_topic}")

    consumer = Consumer({"bootstrap.servers": args.bootstrap, "group.id": f"fraud-scorer-{uuid.uuid4().hex[:8]}",
                         "auto.offset.reset": "earliest", "enable.auto.commit": False})
    producer = Producer({"bootstrap.servers": args.bootstrap, "linger.ms": 5})
    consumer.subscribe([args.in_topic])
    n = 0
    try:
        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                print(f"Kafka hatası: {msg.error()}")
                continue
            result = scorer.score(decode_order(msg.value()))
            if result is None:
                if scorer.skipped % 500 == 1:
                    print(f"Sıra dışı sipariş atlandı (toplam {scorer.skipped}); temiz tekrar için: docker compose down")
                continue
            producer.produce(args.out_topic, key=msg.key(), value=json.dumps(result).encode("utf-8"))
            producer.poll(0)
            n += 1
            if n % 500 == 0:
                print(f"{n} sipariş skorlandı ({result['ts']})")
    except KeyboardInterrupt:
        pass
    finally:
        producer.flush()
        consumer.close()


if __name__ == "__main__":
    main()
