
import numpy as np
import pandas as pd
from pathlib import Path    # Para manejo de rutas de archivos
import logging
import warnings
warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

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

ROLLING_WINDOWS = {"30s": 15, "5min": 150, "15min": 450} #
ROLLING_VARS    = ["speed_rpm", "winding_temp_c", "current_a", "vibration_x", "vibration_y"]
LAG_VARS        = ["speed_rpm", "winding_temp_c", "current_a", "vibration_x"]
LAG_STEPS       = [1, 5, 10]
FAULT_HORIZON   = 300   # 10 min × 30 pasos/min (dt=2s)


def load_data(path):
    path = Path(path)
    log.info(f"Cargando {path}")
    df = pd.read_csv(path, parse_dates=["timestamp"],
        dtype={"speed_rpm":"float32","torque_nm":"float32","winding_temp_c":"float32",
               "current_a":"float32","vibration_x":"float32","vibration_y":"float32",
               "voltage_v":"float32","efficiency":"float32","fault_code":"int8"})
    df = df.sort_values("timestamp").reset_index(drop=True)
    log.info(f"  {len(df):,} filas cargadas")
    return df


def clean_data(df):
    log.info("Limpiando datos...")
    n0 = len(df)

    n_dup = df.duplicated(subset=["timestamp"]).sum()
    if n_dup: df = df.drop_duplicates(subset=["timestamp"])

    numeric = [c for c in PHYSICAL_BOUNDS if c in df.columns]
    n_out = 0
    for col, (lo, hi) in PHYSICAL_BOUNDS.items():
        if col not in df.columns: continue
        mask = (df[col] < lo) | (df[col] > hi)
        n_out += mask.sum()
        df.loc[mask, col] = np.nan

    if n_out: df[numeric] = df[numeric].interpolate(method="linear", limit_direction="both")

    # Separar columnas no numéricas antes del resample
    non_numeric = ["fault_label"] if "fault_label" in df.columns else []
    df_label = df[["timestamp"] + non_numeric].copy() if non_numeric else None

    numeric_df = df.drop(columns=non_numeric)
    numeric_df = numeric_df.set_index("timestamp").resample("2s").mean()
    numeric_df = numeric_df.interpolate(method="time").reset_index()

    # Re-unir fault_label usando merge
    if df_label is not None:
        df_label = df_label.drop_duplicates("timestamp").set_index("timestamp")
        numeric_df = numeric_df.set_index("timestamp")
        numeric_df = numeric_df.join(df_label, how="left")
        numeric_df["fault_label"] = numeric_df["fault_label"].ffill().bfill()
        numeric_df = numeric_df.reset_index()

    df = numeric_df

    log.info(f"  {n0:,} : {len(df):,} filas | {n_dup} duplicados | {n_out} outliers corregidos")
    return df


def validate_data(df):
    log.info("Validando...")
    errors = []
    for col in PHYSICAL_BOUNDS:
        if col not in df.columns: continue
        if df[col].isnull().sum(): errors.append(f"{col} tiene nulos")
    if not df["timestamp"].is_monotonic_increasing: errors.append("timestamps desordenados")
    if len(df) < 1000: errors.append(f"dataset muy pequeño: {len(df)}")
    if "fault_code" in df.columns and (df["fault_code"] > 0).mean() < 0.001:
        errors.append("menos del 0.1% de fallas")
    if errors: raise ValueError("Validación fallida:\n" + "\n".join(errors))
    log.info(f"  OK  {len(df):,} filas sin errores")


def feature_engineering(df):
    log.info("Generando features...")
    df = df.copy()

    # Rolling stats
    for var in ROLLING_VARS:
        if var not in df.columns: continue
        for label, w in ROLLING_WINDOWS.items():
            s = df[var].rolling(w, min_periods=1)
            df[f"{var}_rmean_{label}"] = s.mean().astype("float32")
            df[f"{var}_rstd_{label}"]  = s.std().fillna(0).astype("float32")
            df[f"{var}_rmin_{label}"]  = s.min().astype("float32")
            df[f"{var}_rmax_{label}"]  = s.max().astype("float32")

    # Gradientes
    dt = 2.0
    for col, src in [("temp_gradient","winding_temp_c"),("speed_gradient","speed_rpm"),
                     ("current_gradient","current_a"),("vib_x_gradient","vibration_x")]:
        df[col] = (df[src].diff().fillna(0) / dt).astype("float32")

    # Interacciones físicas
    omega = df["speed_rpm"] * (2 * np.pi / 60)
    df["power_estimated"]     = (omega * df["torque_nm"]).astype("float32")
    df["thermal_stress"]      = (df["winding_temp_c"] / (df["current_a"] + 0.1)).astype("float32")
    df["vibration_magnitude"] = np.sqrt(df["vibration_x"]**2 + df["vibration_y"]**2).astype("float32")
    df["vibration_ratio"]     = (df["vibration_x"] / (df["vibration_y"] + 0.01)).astype("float32")
    df["speed_load_ratio"]    = (df["speed_rpm"] / (df["current_a"] + 0.1)).astype("float32")

    # Lags
    for var in LAG_VARS:
        if var not in df.columns: continue
        for lag in LAG_STEPS:
            df[f"{var}_lag_{lag}"] = df[var].shift(lag).bfill().astype("float32")

    # Temporales
    df["hour_of_day"]    = df["timestamp"].dt.hour.astype("int8")
    df["day_of_week"]    = df["timestamp"].dt.dayofweek.astype("int8")
    df["is_peak_shift"]  = df["hour_of_day"].between(6, 21).astype("int8")
    df["shift"]          = pd.cut(df["hour_of_day"], bins=[-1,6,14,22,24],
                               labels=["night","morning","afternoon","night2"]).astype(str)

    # Target: falla en próximos 10 min
    if "fault_code" in df.columns:
        fault_bin = (df["fault_code"] > 0).astype(int)
        df["will_fault_10min"] = (
            fault_bin.iloc[::-1].rolling(FAULT_HORIZON, min_periods=1).max()
            .iloc[::-1].astype("int8").values
        )
        log.info(f"  Target: {df['will_fault_10min'].mean()*100:.1f}% con falla inminente")

    n_feat = len([c for c in df.columns if c not in
                  ["timestamp","fault_code","fault_label","will_fault_10min","shift"]])
    log.info(f"   {n_feat} features generadas | {len(df.columns)} columnas totales")
    return df


def save_processed_data(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, compression="snappy", engine="pyarrow")
    log.info(f" Guardado: {path}  ({path.stat().st_size/1e6:.1f} MB)")


def run_pipeline(
    input_path="data/raw/motor_data.csv",
    output_path="data/processed/motor_features.parquet",
) -> pd.DataFrame:
    log.info("=" * 55)
    log.info("  PIPELINE ")
    log.info("=" * 55)
    df = load_data(input_path)
    df = clean_data(df)
    validate_data(df)
    df = feature_engineering(df)
    save_processed_data(df, output_path)
    log.info("=" * 55)
    return df


def feature_summary(df: pd.DataFrame) -> pd.DataFrame:

    skip = {"timestamp","fault_code","fault_label","shift","will_fault_10min"}
    cols = [c for c in df.columns if c not in skip]
    s = df[cols].describe().T
    s["null_pct"] = (df[cols].isnull().sum() / len(df) * 100).round(2)
    s["dtype"]    = df[cols].dtypes
    return s


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input",   default="data/raw/motor_data.csv")
    p.add_argument("--output",  default="data/processed/motor_features.parquet")
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    df = run_pipeline(args.input, args.output)
    if args.summary:
        print(feature_summary(df).to_string())