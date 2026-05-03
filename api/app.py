from fastapi import FastAPI
from src.infer import predict_row

app = FastAPI()

@app.post("/predict")
def predict(d: dict):
    y,p = predict_row(d, "API")
    return {"prediction": y, "confidence": p}