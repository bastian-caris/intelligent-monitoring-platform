# Modelo 1 — Clasificador de falla (RandomForestClassifier)
# Modelo 2 — Detector de anomalias (IsolationForest)
# Modelo 3 — Forecasting de temperatura (HistGradientBoostingRegressor)

import json
import logging
import pickle
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingRegressor, IsolationForest
from sklearn.metrics import (
    classification_report, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score,
    precision_recall_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)



EXCLUDE = {"timestamp", "fault_code", "fault_label", "will_fault_10min", "shift"}


def load_features(path: str | Path) -> pd.DataFrame:

    df = pd.read_parquet(path)
    log.info(f"Datos cargados: {df.shape[0]:,} filas x {df.shape[1]} columnas")
    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    # Devuelve la lista de columnas que SI entran al modelo.
    # Filtra todo lo que esta en EXCLUDE.
    # Salida en consola: "Features: 92"
    return [c for c in df.columns if c not in EXCLUDE]


def save_model(obj, path: Path) -> None:
    # Serializa el modelo entrenado a disco con pickle.

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    log.info(f"  Guardado: {path}  ({path.stat().st_size / 1e3:.0f} KB)")


def find_best_threshold(y_true, y_prob, beta: float = 1.0) -> float:
    # El modelo no predice directamente 0 o 1 — predice una probabilidad entre 0 y 1.
    # Esta funcion busca en que valor de corte (threshold) el modelo maximiza F-beta.
    # Con beta=2 se prioriza el recall sobre la precision.

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f_beta = ((1 + beta**2) * precision * recall) / (beta**2 * precision + recall + 1e-9)
    best_idx = np.argmax(f_beta[:-1])
    return float(thresholds[best_idx])


def train_classifier(df: pd.DataFrame, feature_cols: list[str], models_dir: Path) -> dict:

    # Entrena un RandomForest para predecir si el motor fallara en los proximos 10 minutos.
    # Target: columna will_fault_10min (0 = sin falla proxima, 1 = falla inminente).
    #
    # Split temporal: los primeros 80% de filas son train, los ultimos 20% son test.
    # No se hace shuffle porque los datos son una serie temporal — mezclarlos
    # seria hacer trampa (el modelo veria el futuro durante el entrenamiento).


    log.info("-" * 55)
    log.info("  MODELO 1 - Clasificador de falla (will_fault_10min)")
    log.info("-" * 55)

    X = df[feature_cols].values.astype("float32")
    y = df["will_fault_10min"].values

    log.info(f"  Positivos: {y.sum():,} ({y.mean()*100:.1f}%)  |  Negativos: {(1-y).sum():,}")

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    model = RandomForestClassifier(
        n_estimators=200,      # cuantos arboles construye
        max_depth=12,          # profundidad maxima de cada arbol
        min_samples_leaf=20,   # minimo de muestras en cada hoja (evita overfitting)
        max_features="sqrt",   # cada arbol ve sqrt(92) 
        class_weight="balanced",
        n_jobs=-1,             # usa todos los nucleos del CPU en paralelo
        random_state=42,
    )

    log.info("  Entrenando RandomForest (200 arboles)...")
    model.fit(X_train, y_train)

    y_prob    = model.predict_proba(X_test)[:, 1]
    threshold = find_best_threshold(y_test, y_prob, beta=2.0)
    y_pred    = (y_prob >= threshold).astype(int)

    auc    = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)

    log.info(f"  AUC-ROC   : {auc:.4f}")
    log.info(f"  Threshold : {threshold:.3f}")
    log.info(f"  Precision : {report['1']['precision']:.3f}")
    log.info(f"  Recall    : {report['1']['recall']:.3f}")
    log.info(f"  F1        : {report['1']['f1-score']:.3f}")

    importances = pd.Series(model.feature_importances_, index=feature_cols)
    top10 = importances.nlargest(10)
    log.info("  Top-10 features:")
    for feat, imp in top10.items():
        bar = "|" * int(imp * 200)
        log.info(f"    {feat:<40} {imp:.4f}  {bar}")

    save_model(model, models_dir / "classifier.pkl")

    return {
        "model":        "RandomForestClassifier",
        "auc_roc":      round(auc, 4),
        "threshold":    round(threshold, 4),
        "precision":    round(report["1"]["precision"], 4),
        "recall":       round(report["1"]["recall"], 4),
        "f1":           round(report["1"]["f1-score"], 4),
        "top_features": top10.round(4).to_dict(),
        "n_train":      int(split_idx),
        "n_test":       int(len(df) - split_idx),
    }


def train_anomaly_detector(df: pd.DataFrame, feature_cols: list[str], models_dir: Path) -> dict:


    # Entrena un IsolationForest para detectar lecturas anomalas.
    # A diferencia del clasificador, este modelo es NO SUPERVISADO:
    # se entrena solo con datos normales (fault_code == 0) y aprende
    # como se ve el comportamiento normal. Cualquier cosa que se aleje
    # de esa distribucion la marca como anomalia.


    # No usa las 92 features sino solo las 13 variables fisicas directas,
    # porque el IsolationForest funciona mejor con variables de señal pura
    # que con estadisticas derivadas (rolling, lags).
    



    log.info("-" * 55)
    log.info("  MODELO 2 - Detector de anomalias (IsolationForest)")
    log.info("-" * 55)

    anomaly_features = [
        "speed_rpm", "winding_temp_c", "current_a",
        "vibration_x", "vibration_y", "voltage_v", "efficiency",
        "vibration_magnitude", "vibration_ratio",
        "temp_gradient", "current_gradient",
        "power_estimated", "thermal_stress",
    ]
    anomaly_features = [f for f in anomaly_features if f in df.columns]

    df_normal = df[df["fault_code"] == 0]
    X_train   = df_normal[anomaly_features].values.astype("float32")
    X_all     = df[anomaly_features].values.astype("float32")
    y_true    = (df["fault_code"] > 0).astype(int).values

    log.info(f"  Entrenando con {len(df_normal):,} muestras normales")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("iso", IsolationForest(
            n_estimators=200,
            contamination=0.05,  # le dice al modelo que espere 5% de anomalias
            max_features=0.8,    # cada arbol ve el 80% de las features al azar
            random_state=42,
            n_jobs=-1,
        )),
    ])

    pipeline.fit(X_train)

    raw_scores  = pipeline.named_steps["iso"].score_samples(
        pipeline.named_steps["scaler"].transform(X_all)
    )
    predictions = pipeline.predict(X_all)   # devuelve -1 (anomalia) o 1 (normal)
    y_pred_bin  = (predictions == -1).astype(int)

    detected            = ((y_pred_bin == 1) & (y_true == 1)).sum()
    total_faults        = y_true.sum()
    detection_rate      = detected / total_faults if total_faults > 0 else 0
    false_positive_rate = ((y_pred_bin == 1) & (y_true == 0)).sum() / (y_true == 0).sum()

    log.info(f"  Fallas detectadas : {detected:,} / {total_faults:,}  ({detection_rate*100:.1f}%)")
    log.info(f"  Falsos positivos  : {false_positive_rate*100:.2f}%")
    log.info(f"  Score rango       : [{raw_scores.min():.3f}, {raw_scores.max():.3f}]")

    # Se guarda el pipeline completo (scaler + modelo) para que la API
    # pueda normalizar las entradas con el mismo scaler que se uso en entrenamiento.


    artifact = {
        "pipeline":        pipeline,
        "feature_cols":    anomaly_features,
        "threshold_score": float(np.percentile(raw_scores[y_true == 0], 5)),
    }
    save_model(artifact, models_dir / "anomaly.pkl")

    return {
        "model":               "IsolationForest",
        "anomaly_features":    anomaly_features,
        "detection_rate":      round(detection_rate, 4),
        "false_positive_rate": round(false_positive_rate, 4),
        "contamination":       0.05,
        "n_train_normal":      int(len(df_normal)),
    }


def train_forecaster(df: pd.DataFrame, feature_cols: list[str], models_dir: Path) -> dict:
    # Entrena un regresor para predecir la temperatura del bobinado 1 minuto adelante.
    # Target: winding_temp_c desplazada 30 pasos hacia adelante (30 * 2s = 60s).
    # shift(-30) mueve la columna 30 filas hacia arriba, de modo que en cada fila t
    # el target es la temperatura que habra en t+30.
    # Las ultimas 30 filas no tienen target (quedaron NaN) y se descartan con mask.
    # HistGradientBoostingRegressor: version optimizada de GradientBoosting.
    # En lugar de evaluar todos los posibles puntos de corte en cada split,
    # discretiza los valores en histogramas y evalua solo los bordes de bin.


    log.info("-" * 55)
    log.info("  MODELO 3 - Forecasting de temperatura (t+1min)")
    log.info("-" * 55)

    HORIZON = 30                              # pasos hacia adelante a predecir
    target  = df["winding_temp_c"].shift(-HORIZON)

    mask      = ~target.isna()
    X         = df.loc[mask, feature_cols].values.astype("float32")
    y         = target[mask].values.astype("float32")

    split_idx       = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    model = HistGradientBoostingRegressor(
        max_iter=300,          # numero de arboles (equivalente a n_estimators)
        max_depth=5,           # profundidad maxima de cada arbol
        learning_rate=0.05,    # cuanto corrige cada arbol el error del anterior
        min_samples_leaf=20,
        random_state=42,
    )

    log.info("  Entrenando HistGradientBoosting (300 iteraciones)...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae    = mean_absolute_error(y_test, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
    r2     = r2_score(y_test, y_pred)

    log.info(f"  MAE  : {mae:.3f} C")
    log.info(f"  RMSE : {rmse:.3f} C")
    log.info(f"  R2   : {r2:.4f}")

    save_model(model, models_dir / "forecaster.pkl")

    return {
        "model":           "HistGradientBoostingRegressor",
        "horizon_steps":   HORIZON,
        "horizon_seconds": HORIZON * 2,
        "mae_celsius":     round(mae, 4),
        "rmse_celsius":    round(rmse, 4),
        "r2":              round(r2, 4),
        "n_train":         int(split_idx),
        "n_test":          int(len(X) - split_idx),
    }


def run_training(
    data_path:  str | Path = "data/processed/motor_features.parquet",
    models_dir: str | Path = "models/",
) -> dict:
    # Funcion principal. Llama los tres entrenamientos en orden y guarda
    # metadata.json con todas las metricas y la lista de features.
    # Salida final en consola: resumen de los tres modelos en una sola tabla.

    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    log.info("=" * 55)
    log.info("  ENTRENAMIENTO - CAPA 4 ML")
    log.info("=" * 55)

    df           = load_features(data_path)
    feature_cols = get_feature_cols(df)
    log.info(f"  Features: {len(feature_cols)}")

    metrics = {
        "trained_at":   datetime.now().isoformat(),
        "data_path":    str(data_path),
        "n_samples":    len(df),
        "feature_cols": feature_cols,
    }

    metrics["classifier"] = train_classifier(df, feature_cols, models_dir)
    metrics["anomaly"]    = train_anomaly_detector(df, feature_cols, models_dir)
    metrics["forecaster"] = train_forecaster(df, feature_cols, models_dir)

    meta_path = models_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"  Metadata guardada: {meta_path}")

    log.info("=" * 55)
    log.info("  RESUMEN FINAL")
    log.info("=" * 55)
    c = metrics["classifier"]
    a = metrics["anomaly"]
    r = metrics["forecaster"]
    log.info(f"  Clasificador  AUC={c['auc_roc']}  F1={c['f1']}  Recall={c['recall']}")
    log.info(f"  Anomalias     Detection={a['detection_rate']*100:.1f}%  FPR={a['false_positive_rate']*100:.2f}%")
    log.info(f"  Forecaster    MAE={r['mae_celsius']}C  R2={r['r2']}")
    log.info("=" * 55)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrenamiento Capa 4 ML")
    BASE = Path(__file__).parent.parent
    parser.add_argument("--data",   default=str(BASE / "data/processed/motor_features.parquet"))
    parser.add_argument("--models", default=str(BASE / "models/"))
    args = parser.parse_args()
    run_training(args.data, args.models)