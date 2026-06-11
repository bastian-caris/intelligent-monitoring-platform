import numpy as np
import pandas as pd
from pathlib import Path
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Limites fisicos del motor. Cualquier valor fuera de rango se considera
# error del sensor y se reemplaza por NaN antes de interpolar.
PHYSICAL_BOUNDS = {
    "speed_rpm":      (300,  1600),
    "torque_nm":      (0,    200),
    "winding_temp_c": (15,   165),
    "current_a":      (0,    50),
    "vibration_x":    (0,    30),
    "vibration_y":    (0,    30),
    "voltage_v":      (340,  420),
    "efficiency":     (0,    1.05),
}

# Ventanas de rolling en numero de pasos. El sensor mide cada 2s,
# entonces 15 pasos = 30s, 150 pasos = 5min, 450 pasos = 15min.
ROLLING_WINDOWS = {"30s": 15, "5min": 150, "15min": 450}
ROLLING_VARS    = ["speed_rpm", "winding_temp_c", "current_a", "vibration_x", "vibration_y"]
LAG_VARS        = ["speed_rpm", "winding_temp_c", "current_a", "vibration_x"]
LAG_STEPS       = [1, 5, 10]

# Cuantos pasos hacia adelante define el target will_fault_10min.
# 300 pasos * 2s = 600s = 10 minutos.
FAULT_HORIZON = 300


def load_data(path):
    # Lee el CSV crudo y asigna tipos explicitos a cada columna.
    # float32 en vez de float64 reduce el uso de memoria a la mitad.
    # parse_dates convierte la columna timestamp de texto a objeto datetime.
    # Salida en consola: "129,600 filas cargadas"
    path = Path(path)
    log.info(f"Cargando {path}")
    df = pd.read_csv(
        path,
        parse_dates=["timestamp"],
        dtype={
            "speed_rpm":      "float32",
            "torque_nm":      "float32",
            "winding_temp_c": "float32",
            "current_a":      "float32",
            "vibration_x":    "float32",
            "vibration_y":    "float32",
            "voltage_v":      "float32",
            "efficiency":     "float32",
            "fault_code":     "int8",
        }
    )
    df = df.sort_values("timestamp").reset_index(drop=True)
    log.info(f"  {len(df):,} filas cargadas")
    return df


def clean_data(df):
    # Tres pasos en orden:
    # 1. Elimina filas con timestamp duplicado.
    # 2. Marca como NaN los valores fuera de PHYSICAL_BOUNDS e interpola.
    # 3. Garantiza frecuencia regular de 2s con resample. Si hay gaps en
    #    los datos los rellena interpolando entre los vecinos.
    # fault_label es texto y no puede entrar al resample numerico,
    # por eso se separa, se hace el resample, y se vuelve a unir con join.
    # Salida en consola: "129,600 -> 129,600 filas | 0 duplicados | 0 outliers corregidos"
    log.info("Limpiando datos...")
    n0 = len(df)

    n_dup = df.duplicated(subset=["timestamp"]).sum()
    if n_dup:
        df = df.drop_duplicates(subset=["timestamp"])

    numeric = [c for c in PHYSICAL_BOUNDS if c in df.columns]
    n_out = 0
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col not in df.columns:
            continue
        mask = (df[col] < lo) | (df[col] > hi)
        n_out += mask.sum()
        df.loc[mask, col] = np.nan

    if n_out:
        df[numeric] = df[numeric].interpolate(method="linear", limit_direction="both")

    non_numeric = ["fault_label"] if "fault_label" in df.columns else []
    df_label    = df[["timestamp"] + non_numeric].copy() if non_numeric else None

    numeric_df = df.drop(columns=non_numeric)
    numeric_df = numeric_df.set_index("timestamp").resample("2s").mean()
    numeric_df = numeric_df.interpolate(method="time").reset_index()

    if df_label is not None:
        df_label   = df_label.drop_duplicates("timestamp").set_index("timestamp")
        numeric_df = numeric_df.set_index("timestamp")
        numeric_df = numeric_df.join(df_label, how="left")
        numeric_df["fault_label"] = numeric_df["fault_label"].ffill().bfill()
        numeric_df = numeric_df.reset_index()

    df = numeric_df
    log.info(f"  {n0:,} -> {len(df):,} filas | {n_dup} duplicados | {n_out} outliers corregidos")
    return df


def validate_data(df):
    # Cuatro checks que actuan como contrato del dato.
    # Si alguno falla el pipeline lanza ValueError y se detiene.
    # Es mejor fallar aqui que entrenar modelos con datos corruptos.
    # Salida en consola: "OK — 129,600 filas sin errores"
    log.info("Validando...")
    errors = []

    for col in PHYSICAL_BOUNDS:
        if col not in df.columns:
            continue
        if df[col].isnull().sum():
            errors.append(f"{col} tiene nulos")

    if not df["timestamp"].is_monotonic_increasing:
        errors.append("timestamps desordenados")

    if len(df) < 1000:
        errors.append(f"dataset muy pequeno: {len(df)}")

    if "fault_code" in df.columns and (df["fault_code"] > 0).mean() < 0.001:
        errors.append("menos del 0.1% de fallas")

    if errors:
        raise ValueError("Validacion fallida:\n" + "\n".join(errors))

    log.info(f"  OK — {len(df):,} filas sin errores")


def feature_engineering(df):
    # Genera 84 features nuevas a partir de las 8 variables originales.
    # El modelo no puede aprender tendencias viendo solo el valor actual,
    # necesita contexto temporal. Estas features se lo dan.
    # Salida en consola: "92 features generadas | 97 columnas totales"
    log.info("Generando features...")
    df = df.copy()

    # Rolling stats: media, std, min y max en ventanas de 30s, 5min y 15min.
    # Ejemplo: winding_temp_c_rstd_5min detecta inestabilidad termica.
    for var in ROLLING_VARS:
        if var not in df.columns:
            continue
        for label, w in ROLLING_WINDOWS.items():
            s = df[var].rolling(w, min_periods=1)
            df[f"{var}_rmean_{label}"] = s.mean().astype("float32")
            df[f"{var}_rstd_{label}"]  = s.std().fillna(0).astype("float32")
            df[f"{var}_rmin_{label}"]  = s.min().astype("float32")
            df[f"{var}_rmax_{label}"]  = s.max().astype("float32")

    # Gradientes: derivada numerica dX/dt.
    # Una temperatura de 90C estable es muy distinta a una que llego
    # a 90C subiendo 2C por segundo. El gradiente captura esa diferencia.
    dt = 2.0
    for col, src in [
        ("temp_gradient",    "winding_temp_c"),
        ("speed_gradient",   "speed_rpm"),
        ("current_gradient", "current_a"),
        ("vib_x_gradient",   "vibration_x"),
    ]:
        df[col] = (df[src].diff().fillna(0) / dt).astype("float32")

    # Interacciones fisicas: combinaciones de variables con significado real.
    # El modelo puede descubrirlas solo, pero darselas ya calculadas
    # acelera el entrenamiento y mejora la interpretabilidad.
    omega = df["speed_rpm"] * (2 * np.pi / 60)
    df["power_estimated"]     = (omega * df["torque_nm"]).astype("float32")
    df["thermal_stress"]      = (df["winding_temp_c"] / (df["current_a"] + 0.1)).astype("float32")
    df["vibration_magnitude"] = np.sqrt(df["vibration_x"]**2 + df["vibration_y"]**2).astype("float32")
    df["vibration_ratio"]     = (df["vibration_x"] / (df["vibration_y"] + 0.01)).astype("float32")
    df["speed_load_ratio"]    = (df["speed_rpm"] / (df["current_a"] + 0.1)).astype("float32")

    # Lag features: valor de la variable N pasos atras.
    # shift(1) es el valor anterior, shift(5) es 10s atras, shift(10) es 20s atras.
    # Dan memoria temporal al modelo sin necesitar una red neuronal recurrente.
    for var in LAG_VARS:
        if var not in df.columns:
            continue
        for lag in LAG_STEPS:
            df[f"{var}_lag_{lag}"] = df[var].shift(lag).bfill().astype("float32")

    # Features temporales: hora del dia y turno.
    # El modelo aprende que ciertos turnos tienen mas carga y mas fallas.
    df["hour_of_day"]   = df["timestamp"].dt.hour.astype("int8")
    df["day_of_week"]   = df["timestamp"].dt.dayofweek.astype("int8")
    df["is_peak_shift"] = df["hour_of_day"].between(6, 21).astype("int8")
    df["shift"]         = pd.cut(
        df["hour_of_day"],
        bins=[-1, 6, 14, 22, 24],
        labels=["night", "morning", "afternoon", "night2"]
    ).astype(str)

    # Target: 1 si en los proximos 10 minutos ocurre alguna falla, 0 si no.
    # Se calcula invirtiendo el dataframe, aplicando rolling max hacia atras,
    # y volviendo a invertir. Solo existe en entrenamiento, nunca en produccion.
    if "fault_code" in df.columns:
        fault_bin = (df["fault_code"] > 0).astype(int)
        df["will_fault_10min"] = (
            fault_bin.iloc[::-1]
            .rolling(FAULT_HORIZON, min_periods=1)
            .max()
            .iloc[::-1]
            .astype("int8")
            .values
        )
        log.info(f"  Target: {df['will_fault_10min'].mean()*100:.1f}% con falla inminente")

    n_feat = len([c for c in df.columns if c not in
                  ["timestamp", "fault_code", "fault_label", "will_fault_10min", "shift"]])
    log.info(f"  {n_feat} features generadas | {len(df.columns)} columnas totales")
    return df


def save_processed_data(df, path):
    # Guarda en formato Parquet con compresion snappy.
    # mkdir crea la carpeta data/processed/ si no existe.
    # Parquet es columnar: si el modelo solo necesita 2 columnas,
    # solo lee esas 2 del disco sin cargar las otras 95.
    # Salida en consola: "Guardado: data/processed/motor_features.parquet (29.5 MB)"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, compression="snappy", engine="pyarrow")
    log.info(f"Guardado: {path}  ({path.stat().st_size/1e6:.1f} MB)")


def run_pipeline(
    input_path="data/raw/motor_data.csv",
    output_path="data/processed/motor_features.parquet",
) -> pd.DataFrame:
    # Ejecuta las 5 etapas en orden.
    # Si validate_data falla, el pipeline se detiene y no guarda nada.
    log.info("=" * 55)
    log.info("  PIPELINE - DATA ENGINEERING")
    log.info("=" * 55)
    df = load_data(input_path)
    df = clean_data(df)
    validate_data(df)
    df = feature_engineering(df)
    save_processed_data(df, output_path)
    log.info("=" * 55)
    return df


def feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    # Resumen estadistico de todas las features. Util para diagnostico.
    # Se llama con --summary desde la terminal.
    skip = {"timestamp", "fault_code", "fault_label", "shift", "will_fault_10min"}
    cols = [c for c in df.columns if c not in skip]
    s = df[cols].describe().T
    s["null_pct"] = (df[cols].isnull().sum() / len(df) * 100).round(2)
    s["dtype"]    = df[cols].dtypes
    return s


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input",   default="data/raw/motor_data.csv")
    p.add_argument("--summary", action="store_true")
    p.add_argument("--output",  default="predictive-maintenance-platform/data/processed/motor_features.parquet")
    args = p.parse_args()
    df = run_pipeline(args.input, args.output)
    if args.summary:
        print(feature_summary(df).to_string())