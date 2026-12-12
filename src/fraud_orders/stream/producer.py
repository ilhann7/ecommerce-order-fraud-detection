import argparse
import time
from datetime import date
from pathlib import Path

import pandas as pd

from fraud_orders.stream.kafka_util import ensure_reachable
from fraud_orders.stream.messages import encode_order


def replay_schedule(orders: pd.DataFrame, start: date, end: date, seconds_per_day: float) -> list[tuple[float, dict]]:
    t0 = pd.Timestamp(start)
    t1 = pd.Timestamp(end) + pd.Timedelta(days=1)
    sub = orders[(orders.ts >= t0) & (orders.ts < t1)].sort_values(["ts", "order_id"], kind="stable")
    return [((r["ts"] - t0).total_seconds() / 86400 * seconds_per_day, r) for r in sub.to_dict("records")]


def main(argv: list[str] | None = None) -> None:
    from confluent_kafka import Producer

    ap = argparse.ArgumentParser(description="Sipariş tablosunu hızlandırılmış zamanla Kafka'ya basar.")
    ap.add_argument("--orders", type=Path, required=True)
    ap.add_argument("--bootstrap", default="localhost:9092")
    ap.add_argument("--topic", default="orders")
    ap.add_argument("--start", type=date.fromisoformat, default=date(2018, 5, 1))
    ap.add_argument("--end", type=date.fromisoformat, default=date(2018, 8, 31))
    ap.add_argument("--seconds-per-day", type=float, default=10.0)
    ap.add_argument("--connect-timeout", type=float, default=10.0)
    args = ap.parse_args(argv)

    ensure_reachable(args.bootstrap, args.connect_timeout)
    schedule = replay_schedule(pd.read_parquet(args.orders), args.start, args.end, args.seconds_per_day)
    producer = Producer({"bootstrap.servers": args.bootstrap, "linger.ms": 5})
    print(f"{len(schedule)} sipariş, {args.start} – {args.end}, 1 gün = {args.seconds_per_day} sn")
    wall0 = time.monotonic()
    for i, (sec, order) in enumerate(schedule, 1):
        wait = wall0 + sec - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        producer.produce(args.topic, key=str(order["order_id"]).encode(), value=encode_order(order))
        producer.poll(0)
        if i % 500 == 0:
            print(f"{i} gönderildi ({order['ts']})")
    producer.flush()
    print("Bitti.")


if __name__ == "__main__":
    main()
