import lorem
import joblib
import pandas as pd
from fastapi import FastAPI, Query
from pydantic import BaseModel

MODEL_VERSION = "v3.0"
VARIANT = "titanic_regression"

app = FastAPI(title="Inference API", version=MODEL_VERSION)


_bundle = joblib.load("model.pkl")
_model = _bundle["model"]
_columns = _bundle["columns"]


class Passenger(BaseModel):
    Pclass: int
    Sex: str
    Age: float
    SibSp: int
    Parch: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/infer")
def infer(size: str = Query("sentence")) -> dict:
    if size == "paragraph":
        result = lorem.paragraph()
    elif size == "text":
        result = lorem.text()
    else:
        result = lorem.sentence()
    return {"model_version": "v2.0", "result": result}


@app.post("/predict")
def predict(p: Passenger) -> dict:
    row = pd.DataFrame([p.dict()])
    row = pd.get_dummies(row, columns=["Sex"])
    row = row.reindex(columns=_columns, fill_value=0)
    fare_pred = float(_model.predict(row)[0])
    fare_estimate = round(fare_pred, 2)

    return {
        "model_version": MODEL_VERSION,
        "variant": VARIANT,
        "fare_estimate": fare_estimate
    }