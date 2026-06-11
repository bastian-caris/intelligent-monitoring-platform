import json
import pickle
import logging
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

# Rutas a los modelos. Relativas al directorio desde donde se lanza uvicorn,
# que debe ser siempre la raiz del proyecto.
BASE          = Path(__file__).parent.parent
MODELS_DIR    = BASE / "models"
METADATA_PATH = MODELS_DIR / "metadata.json"

# state guarda los modelos cargados en memoria para reutilizarlos en cada request.
# Se llena una sola vez al arrancar la API en el bloque lifespan.
state: dict = {}

# Ventana deslizante de las ultimas 450 lecturas (15 min a dt=2s).
# Se usa para calcular rolling stats y lags en cada request,
# igual que feature_engineering en preprocess.py pero en tiempo real.
HISTORY_MAXLEN = 450
history: deque = deque(maxlen=HISTORY_MAXLEN)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Se ejecuta al arrancar la API. Carga los tres modelos y el metadata desde disco.
    # Despues de esto los modelos viven en RAM — no vuelve a leer disco por request.
    # Si falta algun archivo lanza RuntimeError antes de aceptar cualquier request.
    log.info("Cargando modelos...")

    if not METADATA_PATH.exists():
        raise RuntimeError(f"No se encontro {METADATA_PATH}. Ejecuta src/train.py primero.")

    with open(METADATA_PATH) as f:
        meta = json.load(f)

    def load_pkl(name: str):
        path = MODELS_DIR / name
        if not path.exists():
            raise RuntimeError(f"Modelo no encontrado: {path}")
        with open(path, "rb") as f:
            return pickle.load(f)

    state["meta"]       = meta
    state["classifier"] = load_pkl("classifier.pkl")
    state["anomaly"]    = load_pkl("anomaly.pkl")
    state["forecaster"] = load_pkl("forecaster.pkl")
    state["started_at"] = datetime.now().isoformat()

    log.info(f"3 modelos cargados")
    yield
    log.info("API apagada.")


app = FastAPI(
    title="Motor Monitoring API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SensorReading(BaseModel):
    # Las 8 variables que llegan del sensor fisico.
    # Pydantic valida los rangos antes de que el request llegue al modelo.
    # Todos los demas features (rolling, lags, gradientes) se calculan
    # internamente en build_features().
    speed_rpm:      float = Field(..., ge=0,   le=2000)
    torque_nm:      float = Field(..., ge=0,   le=300)
    winding_temp_c: float = Field(..., ge=0,   le=200)
    current_a:      float = Field(..., ge=0,   le=100)
    vibration_x:    float = Field(..., ge=0,   le=50)
    vibration_y:    float = Field(..., ge=0,   le=50)
    voltage_v:      float = Field(..., ge=200, le=500)
    efficiency:     float = Field(..., ge=0,   le=1.1)
    timestamp:      Optional[str] = None

    model_config = {"json_schema_extra": {"example": {
        "speed_rpm": 1450.0, "torque_nm": 85.0, "winding_temp_c": 72.0,
        "current_a": 24.0, "vibration_x": 1.8, "vibration_y": 1.6,
        "voltage_v": 381.0, "efficiency": 0.87,
    }}}


def build_features(reading: SensorReading) -> np.ndarray:
    # Reconstruye el vector de 92 features a partir de una sola lectura del sensor.
    # Usa la ventana deslizante `history` para calcular rolling stats y lags,
    # igual que feature_engineering() en preprocess.py pero incrementalmente.
    # En el primer request (historia vacia) los rolling y lags usan el valor actual.
    r = reading

    omega        = r.speed_rpm * 2 * np.pi / 60
    vib_mag      = np.sqrt(r.vibration_x**2 + r.vibration_y**2)
    vib_ratio    = r.vibration_x / (r.vibration_y + 0.01)
    power_est    = omega * r.torque_nm
    therm_stress = r.winding_temp_c / (r.current_a + 0.1)
    speed_load   = r.speed_rpm / (r.current_a + 0.1)

    snap = {
        "speed_rpm": r.speed_rpm, "torque_nm": r.torque_nm,
        "winding_temp_c": r.winding_temp_c, "current_a": r.current_a,
        "vibration_x": r.vibration_x, "vibration_y": r.vibration_y,
        "voltage_v": r.voltage_v, "efficiency": r.efficiency,
        "vibration_magnitude": vib_mag, "vibration_ratio": vib_ratio,
        "power_estimated": power_est, "thermal_stress": therm_stress,
        "speed_load_ratio": speed_load,
    }

    history.append(snap)

    def rolling_stats(key: str, window: int) -> tuple:
        arr = np.array([h[key] for h in history], dtype=np.float32)[-window:]
        return arr.mean(), (arr.std() if len(arr) > 1 else 0.0), arr.min(), arr.max()

    def lag(key: str, n: int) -> float:
        arr = [h[key] for h in history]
        return arr[-n - 1] if len(arr) > n else arr[0]

    def gradient(key: str) -> float:
        arr = [h[key] for h in history]
        return (arr[-1] - arr[-2]) / 2.0 if len(arr) >= 2 else 0.0

    now  = datetime.now()
    hour = now.hour

    ROLLING_VARS = ["speed_rpm", "winding_temp_c", "current_a", "vibration_x", "vibration_y"]
    WINDOWS      = {"30s": 15, "5min": 150, "15min": 450}
    LAG_VARS     = ["speed_rpm", "winding_temp_c", "current_a", "vibration_x"]
    LAG_STEPS    = [1, 5, 10]

    feat = {}

    for k in ["speed_rpm", "torque_nm", "winding_temp_c", "current_a",
              "vibration_x", "vibration_y", "voltage_v", "efficiency"]:
        feat[k] = snap[k]

    for var in ROLLING_VARS:
        for label, w in WINDOWS.items():
            mn, std, mi, mx = rolling_stats(var, w)
            feat[f"{var}_rmean_{label}"] = mn
            feat[f"{var}_rstd_{label}"]  = std
            feat[f"{var}_rmin_{label}"]  = mi
            feat[f"{var}_rmax_{label}"]  = mx

    feat["temp_gradient"]    = gradient("winding_temp_c")
    feat["speed_gradient"]   = gradient("speed_rpm")
    feat["current_gradient"] = gradient("current_a")
    feat["vib_x_gradient"]   = gradient("vibration_x")

    feat["power_estimated"]     = power_est
    feat["thermal_stress"]      = therm_stress
    feat["vibration_magnitude"] = vib_mag
    feat["vibration_ratio"]     = vib_ratio
    feat["speed_load_ratio"]    = speed_load

    for var in LAG_VARS:
        for lag_n in LAG_STEPS:
            feat[f"{var}_lag_{lag_n}"] = lag(var, lag_n)

    feat["hour_of_day"]   = hour
    feat["day_of_week"]   = now.weekday()
    feat["is_peak_shift"] = int(6 <= hour <= 21)

    feature_cols = state["meta"]["feature_cols"]
    return np.array([feat.get(c, 0.0) for c in feature_cols], dtype=np.float32)


@app.get("/status")
def status():
    # Devuelve el estado de la API y las metricas de los modelos cargados.
    # Util para verificar que la API arranco correctamente.
    meta = state.get("meta", {})
    return {
        "status":     "ok",
        "started_at": state.get("started_at"),
        "models": {
            "classifier": {
                "type":      "RandomForestClassifier",
                "auc_roc":   meta.get("auc"),
                "f1":        meta.get("f1"),
                "threshold": meta.get("threshold"),
            },
            "anomaly": {
                "type":       "IsolationForest",
                "n_features": len(meta.get("anomaly_features", [])),
            },
            "forecaster": meta.get("forecaster", {}),
        },
        "history_length": len(history),
    }


@app.post("/predict")
def predict(reading: SensorReading):
    # Predice si el motor fallara en los proximos 10 minutos.
    # Devuelve risk (high/medium/low), la probabilidad numerica, y una
    # explicacion en lenguaje natural que el agente IA puede usar directamente.
    try:
        X         = build_features(reading).reshape(1, -1)
        prob      = float(state["classifier"].predict_proba(X)[0][1])
        threshold = state["meta"].get("threshold", 0.4)

        if prob >= threshold + 0.2:
            risk = "high"
        elif prob >= threshold:
            risk = "medium"
        else:
            risk = "low"

        if risk == "high":
            explanation = (
                f"Probabilidad de falla critica: {prob*100:.1f}%. "
                f"Temperatura ({reading.winding_temp_c}C) y vibracion "
                f"({reading.vibration_x:.2f} mm/s) en rangos de riesgo."
            )
        elif risk == "medium":
            explanation = f"Riesgo moderado de falla: {prob*100:.1f}%. Se recomienda monitoreo frecuente."
        else:
            explanation = f"Motor operando normalmente. Probabilidad de falla: {prob*100:.1f}%."

        return {
            "risk":        risk,
            "probability": round(prob, 4),
            "threshold":   threshold,
            "explanation": explanation,
            "timestamp":   datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/anomaly")
def anomaly(reading: SensorReading):
    # Detecta si la lectura actual es anomala respecto al comportamiento normal.
    # score: mas negativo = mas alejado de la distribucion normal.
    # severity se define por umbrales empiricos sobre el score.
    try:
        artifact         = state["anomaly"]
        pipeline         = artifact["pipeline"]
        anomaly_features = artifact["feature_cols"]

        r            = reading
        omega        = r.speed_rpm * 2 * np.pi / 60
        vib_mag      = np.sqrt(r.vibration_x**2 + r.vibration_y**2)
        vib_ratio    = r.vibration_x / (r.vibration_y + 0.01)
        power_est    = omega * r.torque_nm
        therm_stress = r.winding_temp_c / (r.current_a + 0.1)

        snap_full = {
            "speed_rpm": r.speed_rpm, "winding_temp_c": r.winding_temp_c,
            "current_a": r.current_a, "vibration_x": r.vibration_x,
            "vibration_y": r.vibration_y, "voltage_v": r.voltage_v,
            "efficiency": r.efficiency, "vibration_magnitude": vib_mag,
            "vibration_ratio": vib_ratio, "power_estimated": power_est,
            "thermal_stress": therm_stress,
            "temp_gradient": 0.0, "current_gradient": 0.0,
        }
        X_an = np.array([[snap_full.get(f, 0.0) for f in anomaly_features]], dtype=np.float32)

        pred       = pipeline.predict(X_an)[0]
        score      = float(pipeline.named_steps["iso"].score_samples(
            pipeline.named_steps["scaler"].transform(X_an)
        )[0])
        is_anomaly = pred == -1

        if score < -0.15:
            severity = "critical"
        elif score < -0.05:
            severity = "warning"
        else:
            severity = "normal"

        if is_anomaly:
            suspects = []
            if r.vibration_x > 5.0 or r.vibration_y > 5.0:
                suspects.append(f"vibracion elevada ({r.vibration_x:.1f} mm/s)")
            if r.winding_temp_c > 100:
                suspects.append(f"temperatura alta ({r.winding_temp_c:.1f}C)")
            if r.current_a > 30:
                suspects.append(f"corriente elevada ({r.current_a:.1f}A)")
            cause       = ", ".join(suspects) if suspects else "patron multivariable fuera de distribucion"
            explanation = f"Anomalia detectada (score={score:.3f}). Posible causa: {cause}."
        else:
            explanation = f"Lectura dentro de parametros normales (score={score:.3f})."

        return {
            "is_anomaly":  is_anomaly,
            "score":       round(score, 4),
            "severity":    severity,
            "explanation": explanation,
            "timestamp":   datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/forecast")
def forecast(reading: SensorReading):
    # Predice la temperatura del bobinado en 1 minuto (30 pasos x 2s).
    # trend se define por el delta entre temperatura actual y predicha.
    try:
        X             = build_features(reading).reshape(1, -1)
        temp_forecast = float(state["forecaster"].predict(X)[0])
        temp_now      = reading.winding_temp_c
        delta         = temp_forecast - temp_now

        if delta > 0.5:
            trend = "rising"
        elif delta < -0.5:
            trend = "cooling"
        else:
            trend = "stable"

        explanation = (
            f"Temperatura actual: {temp_now:.1f}C. "
            f"En 1 minuto se espera: {temp_forecast:.1f}C "
            f"({abs(delta):.2f}C). Tendencia: {trend}."
        )

        return {
            "temp_now":      round(temp_now, 2),
            "temp_forecast": round(temp_forecast, 2),
            "delta_celsius": round(delta, 3),
            "trend":         trend,
            "horizon":       "60 segundos",
            "explanation":   explanation,
            "timestamp":     datetime.now().isoformat(),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/analyze")
def analyze(reading: SensorReading):
    # Llama los tres modelos en un solo request.
    # Endpoint disenado para el agente IA — recibe todo el contexto de una sola vez
    # en vez de hacer tres requests separados.
    pred_result    = predict(reading)
    anomaly_result = anomaly(reading)
    forecast_result = forecast(reading)

    risk    = pred_result["risk"]
    is_anom = anomaly_result["is_anomaly"]
    trend   = forecast_result["trend"]

    if risk == "high" or (is_anom and risk == "medium"):
        alert_level = "CRITICO"
    elif risk == "medium" or is_anom:
        alert_level = "ATENCION"
    else:
        alert_level = "NORMAL"

    summary = (
        f"[{alert_level}] Motor evaluado a las {datetime.now().strftime('%H:%M:%S')}. "
        f"Riesgo de falla: {risk} ({pred_result['probability']*100:.1f}%). "
        f"Anomalia: {'si' if is_anom else 'no'}. "
        f"Temperatura: {forecast_result['temp_now']}C -> {forecast_result['temp_forecast']}C ({trend})."
    )

    return {
        "predict":     pred_result,
        "anomaly":     anomaly_result,
        "forecast":    forecast_result,
        "summary":     summary,
        "alert_level": alert_level,
    }