from pyspark.sql import SparkSession
import pandas as pd
from src.infer import predict_row

spark = SparkSession.builder.appName("fraud").getOrCreate()

df = spark.readStream.format("kafka") \
    .option("kafka.bootstrap.servers","localhost:9092") \
    .option("subscribe","tx").load()

def run(batch,_):
    pdf = batch.selectExpr("CAST(value AS STRING)").toPandas()
    if pdf.empty: return

    rows = pdf["value"].apply(eval).apply(pd.Series)

    fraud_count = 0
    total = 0

    for idx,r in rows.iterrows():
        pred, prob = predict_row(r.to_dict(), idx)

        total += 1
        if pred: fraud_count += 1

        # MITRE mapping
        tactic = "Impact" if r["Amount"]>1000 else "Execution" if r["Time"]<10 else "Normal"
        print(f"[MITRE] Tx {idx} → {tactic}")

    if total:
        rate = fraud_count/total
        print("\n[MONITOR]")
        print(f"Processed: {total}")
        print(f"Fraud: {fraud_count}")
        print(f"Rate: {rate:.4f}")
        if rate > 0.02:
            print("⚠️ ALERT: Fraud spike")

df.writeStream.foreachBatch(run).start().awaitTermination()