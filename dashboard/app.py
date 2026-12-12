import json
import time
import uuid

import pandas as pd
import streamlit as st
from confluent_kafka import Consumer

from fraud_orders.models import MODEL_NAMES
from fraud_orders.stream.live import flatten_scores, live_summary

st.set_page_config(page_title="Canlı sipariş skorlama", layout="wide")
st.title("Canlı sipariş dolandırıcılık skorlama")

bootstrap = st.sidebar.text_input("Kafka", "localhost:9092")
topic = st.sidebar.text_input("Konu", "scores")
k = st.sidebar.number_input("Günlük k", 1, 100, 10)
refresh = st.sidebar.slider("Yenileme (sn)", 1, 10, 2)

if "consumer" not in st.session_state or st.session_state.get("bootstrap") != bootstrap:
    c = Consumer({"bootstrap.servers": bootstrap, "group.id": f"dashboard-{uuid.uuid4().hex[:8]}",
                  "auto.offset.reset": "earliest", "enable.auto.commit": False})
    c.subscribe([topic])
    st.session_state.update(consumer=c, bootstrap=bootstrap, rows=[])

for msg in st.session_state.consumer.consume(num_messages=5000, timeout=1.0):
    if msg.error() is None:
        st.session_state.rows.append(json.loads(msg.value()))

rows = st.session_state.rows
if not rows:
    st.info("Henüz skor yok. Skorlayıcı ve producer çalışıyor mu?")
else:
    df = pd.DataFrame(rows)
    flat = flatten_scores(df)
    caught, by_scenario = live_summary(df, int(k))
    c1, c2, c3 = st.columns(3)
    c1.metric("Skorlanan sipariş", len(flat))
    c2.metric("Gerçek fraud", int(flat.is_fraud.sum()))
    c3.metric("Son sipariş zamanı", str(flat.ts.max()))

    st.subheader("Son 50 sipariş")
    last = flat.sort_values(["ts", "order_id"]).tail(50).iloc[::-1]
    cols = ["ts", "order_id", *[m for m in MODEL_NAMES if m in last.columns], "scenario"]
    st.dataframe(last[cols], use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    left.subheader(f"Günlük top-{int(k)}'da yakalanan fraud")
    left.dataframe(caught.iloc[::-1], use_container_width=True)
    right.subheader("Senaryo bazında yakalama (günlük top-k)")
    right.dataframe(by_scenario, use_container_width=True)

time.sleep(refresh)
st.rerun()
