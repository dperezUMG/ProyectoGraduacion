# app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib, time

app = FastAPI(title="Recommender API", version="1.0")

seg_scaler = joblib.load("models/seg_scaler.joblib")
seg_model  = joblib.load("models/seg_kmeans.joblib")
prop_model = joblib.load("models/propensity.joblib")

class FeatureVector(BaseModel):
    cliente_hash: str = Field(..., min_length=8, max_length=64)
    frecuencia_90: float
    monetario_90: float
    ticket_prom_90: float
    recencia_dias: float
    ratio_freq_30_90: float
    ratio_monet_30_90: float

SLO_P95_MS = 200
SLO_P99_MS = 350

@app.post("/score")
def score(v: FeatureVector):
    t0 = time.perf_counter()
    try:
        X = [[v.frecuencia_90, v.monetario_90, v.ticket_prom_90,
              v.recencia_dias, v.ratio_freq_30_90, v.ratio_monet_30_90]]
        seg = int(seg_model.predict(seg_scaler.transform(X))[0])
        pbuy = float(prop_model.predict_proba(X)[0,1])
        out = {"cliente_hash": v.cliente_hash, "segmento": seg, "p_compra": round(pbuy, 4)}
        return out
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Entrada inválida: {e}")
    finally:
        elapsed_ms = (time.perf_counter() - t0) * 1000
        # Aquí se enviaría a Prometheus/StatsD; logging simple para la muestra:
        print(f"latency_ms={elapsed_ms:.1f}")
