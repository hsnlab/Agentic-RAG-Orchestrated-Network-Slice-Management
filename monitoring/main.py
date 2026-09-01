from kafka import KafkaConsumer
import pandas as pd
from io import StringIO

KAFKA_SERVER = "10.195.0.61:9092"
TOPIC = "fusion_pm_csv"

consumer = KafkaConsumer(
    TOPIC,
    bootstrap_servers=KAFKA_SERVER,
    auto_offset_reset="earliest",
    group_id=None
)

print(f"Connected to Kafka: {KAFKA_SERVER}")
print(f"Listening on topic: {TOPIC}")

for message in consumer:
    csv_text = message.value.decode("utf-8")

    df = pd.read_csv(StringIO(csv_text))

    print(df)
    print(df.shape)
    print(df.columns.tolist())