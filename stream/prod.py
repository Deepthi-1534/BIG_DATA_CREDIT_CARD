from kafka import KafkaProducer
import pandas as pd, json, time

p = KafkaProducer(
    bootstrap_servers="localhost:9092",
    value_serializer=lambda v: json.dumps(v).encode()
)

df = pd.read_csv("../data/creditcard.csv")

for i,r in df.iterrows():
    p.send("tx", r.to_dict())
    print(f"[KAFKA] Sent Tx: {i}")
    time.sleep(0.01)