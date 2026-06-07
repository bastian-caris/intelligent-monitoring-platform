# Genera datos sintéticos realistas de un motor eléctrico trifásico.
# Incluye condiciones normales, degradación progresiva y fallas inyectadas.

# Variables simuladas:
#  - speed_rpm       : velocidad angular (rpm)
#  - torque_nm       : torque en el eje (Nm)
#  - winding_temp_c  : temperatura del bobinado (°C)
#  - current_a       : corriente de fase (A)
#  - vibration_x     : vibración eje X (mm/s)
#  - vibration_y     : vibración eje Y (mm/s)
#  - voltage_v       : voltaje de alimentación (V)
#  - efficiency      : eficiencia calculada (0-1)
#  - fault_type      : etiqueta de falla (0=normal, 1=sobrecalentamiento,
#                     2=desbalanceo, 3=falla de rodamiento, 4=sobrecarga)

# Modelo físico simplificado:
#  P_out = torque * omega
#  P_in  = voltage * current * sqrt(3) * pf
#  eff   = P_out / P_in
#  T_winding[k+1] = T_winding[k] + dt * (alpha * I^2 - beta * (T - T_ambient))






# Librerias utilizadas
import numpy as np
import pandas as pd
from pathlib import Path  # Para manejar rutas de archivos de manera más fácil
import argparse      # Para analizar los argumentos de la línea de comandos


MOTOR = {
    "rated_power_kw": 15.0,      # Potencia nominal en kW
    "rated_speed_rpm": 1480.0,   # Velocidad nominal en RPM
    "rated_torque_nm": 96.8,     # Torque nominal en Nm
    "rated_current_a": 28.5,     # Corriente nominal en A
    "rated_voltage_v": 380.0,    # Voltaje nominal en V
    "power_factor": 0.87,        # Factor de potencia
    "poles": 4,                  # Número de polos del motor
    "thermal_alpha": 0.0012,     # coef. calentamiento por corriente
    "thermal_beta": 0.0045,      # coef. disipación térmica
    "ambient_temp_c": 25.0,      # Temperatura ambiente en °C
    "max_winding_temp_c": 120.0, # Temperatura máxima del bobinado en °C 
}




SIM = {                   # Diccionario con parámetros de simulación
    "duration_hours": 72, # Duración total de la simulación en horas
    "dt_seconds": 2,      # Paso de tiempo en segundos
    "seed": 42,           # Semilla para reproducibilidad de la simulación
}

FAULT_LABELS = {          # Diccionario para mapear etiquetas de falla a nombres legibles
                          # La idea es clasificar cada paso de tiempo con una etiqueta que indique si el motor está en condiciones normales o si presenta alguna falla específica
    0: "normal",        
    1: "overheating",   
    2: "imbalance",
    3: "bearing_fault", 
    4: "overload", 
}




def inject_faults(n_steps: int, rng: np.random.Generator) -> np.ndarray: # Función para inyectar fallas en la simulación

    labels = np.zeros(n_steps, dtype=int) 

    # Cada tipo de falla ocurre 2-3 veces, con duración variable

    fault_specs = [
        (1, 3, 600, 1200),  
        (2, 4, 300, 900),
        (3, 2, 800, 2000),
        (4, 3, 400, 1000),
    ]

    for fault_type, n_events, dur_min, dur_max in fault_specs: # Iterar sobre cada tipo de falla y sus especificaciones
        for _ in range(n_events):
            start = rng.integers(0, n_steps - dur_max)
            duration = rng.integers(dur_min, dur_max)
            labels[start : start + duration] = fault_type

    return labels

# Función principal de simulación que genera el DataFrame con los datos simulados
def simulate( 
    duration_hours: float = SIM["duration_hours"],
    dt_seconds: int = SIM["dt_seconds"],
    seed: int = SIM["seed"],
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_steps = int(duration_hours * 3600 / dt_seconds)
    timestamps = pd.date_range(
        start="2024-01-15 06:00:00", periods=n_steps, freq=f"{dt_seconds}s"
    )

    fault_labels = inject_faults(n_steps, rng)


    speed     = np.zeros(n_steps)
    torque    = np.zeros(n_steps)
    winding_t = np.zeros(n_steps)
    current   = np.zeros(n_steps)
    vibration_x = np.zeros(n_steps)
    vibration_y = np.zeros(n_steps)
    voltage   = np.zeros(n_steps)
    efficiency = np.zeros(n_steps)


    winding_t[0] = MOTOR["ambient_temp_c"] + 15.0  # ya algo caliente al inicio


    hours = (np.arange(n_steps) * dt_seconds / 3600) % 24 # Hora del día para perfil de carga
    load_profile = np.where(
        (hours >= 6) & (hours < 14), 0.85,
        np.where((hours >= 14) & (hours < 22), 0.70, 0.30)
    )


    for k in range(n_steps):
        fault = fault_labels[k]
        load  = load_profile[k]

        # Modificadores según tipo de falla
        load_mod  = 1.0
        speed_mod = 1.0
        vib_mod   = 1.0
        volt_mod  = 1.0

        if fault == 1:   # Sobrecalentamiento = mayor corriente
            load_mod = 1.25
        elif fault == 2: # Desbalanceo = vibración alta + velocidad inestable
            vib_mod   = 4.5
            speed_mod = 0.97
        elif fault == 3: # Rodamiento = vibración muy alta, torque irregular
            vib_mod   = 7.0
            speed_mod = 0.94
            load_mod  = 1.15
        elif fault == 4: # Sobrecarga = corriente + temperatura elevadas
            load_mod  = 1.45
            speed_mod = 0.90

        # Velocidad (rpm) con ruido gaussiano + bajada bajo carga
        spd_setpoint = MOTOR["rated_speed_rpm"] * speed_mod * load
        speed[k] = max(0, spd_setpoint + rng.normal(0, 8))

        # Torque (Nm)
        torque[k] = max(0, MOTOR["rated_torque_nm"] * load * load_mod
                        + rng.normal(0, 2.5))

        # Corriente (A) proporcional a carga
        current[k] = max(0, MOTOR["rated_current_a"] * load * load_mod
                         + rng.normal(0, 0.8))

        # Voltaje (V) con fluctuaciones de red
        voltage[k] = MOTOR["rated_voltage_v"] * volt_mod + rng.normal(0, 4.0)

        # Vibración (mm/s RMS) ruido base + pico en fallas
        base_vib = 1.5 + load * 1.2
        vibration_x[k] = max(0, base_vib * vib_mod + rng.normal(0, 0.3))
        vibration_y[k] = max(0, base_vib * vib_mod * 0.9 + rng.normal(0, 0.25))

        # Temperatura del bobinado modelo térmico diferencial
        I = current[k]
        T_prev = winding_t[k - 1] if k > 0 else winding_t[0]
        dT = dt_seconds * (
            MOTOR["thermal_alpha"] * I**2
            - MOTOR["thermal_beta"] * (T_prev - MOTOR["ambient_temp_c"])
        )
        winding_t[k] = np.clip(T_prev + dT + rng.normal(0, 0.3), 20, 160)

        # Eficiencia
        omega = speed[k] * 2 * np.pi / 60
        P_out = torque[k] * omega
        P_in  = voltage[k] * current[k] * np.sqrt(3) * MOTOR["power_factor"]
        efficiency[k] = np.clip(P_out / (P_in + 1e-6), 0.0, 1.0)


    df = pd.DataFrame({ # Construir DataFrame con todas las variables simuladas
        "timestamp":    timestamps,
        "speed_rpm":    np.round(speed, 2),
        "torque_nm":    np.round(torque, 2),
        "winding_temp_c": np.round(winding_t, 2),
        "current_a":    np.round(current, 2),
        "vibration_x":  np.round(vibration_x, 3),
        "vibration_y":  np.round(vibration_y, 3),
        "voltage_v":    np.round(voltage, 2),
        "efficiency":   np.round(efficiency, 4),
        "fault_code":   fault_labels,
        "fault_label":  [FAULT_LABELS[f] for f in fault_labels],
    })

    return df






def print_summary(df: pd.DataFrame) -> None:  # Imprime resumen estadístico y distribución de fallas

    print("RESUMEN DE SIMULACIÓN")
    print("\n")
    print(f"  Total de muestras   : {len(df):,}")
    print(f"  Duración simulada   : {len(df) * SIM['dt_seconds'] / 3600:.1f} horas")
    print(f"  Fecha inicio        : {df['timestamp'].iloc[0]}")
    print(f"  Fecha fin           : {df['timestamp'].iloc[-1]}")
    print(f"  Frecuencia          : cada {SIM['dt_seconds']} segundos")
    print()
    print("Distribución de fallas:")
    counts = df["fault_label"].value_counts()
    for label, count in counts.items():
        pct = count / len(df) * 100
        bar = "█" * int(pct / 2)
        print(f"    {label:<18} {count:>6,}  {pct:5.1f}%  {bar}")
    print()
    print( "Estadísticas de variables clave:")
    cols = ["speed_rpm", "winding_temp_c", "current_a", "vibration_x", "efficiency"]
    print(df[cols].describe().round(2).to_string())
    print("═" * 60 + "\n")

    
def main(): # Función principal para ejecutar la simulación y guardar resultados
    parser = argparse.ArgumentParser(description="Simulador de motor eléctrico") # Se define parser para argumentos de línea de comandos
    parser.add_argument("--hours",  type=float, default=72,  help="Duración en horas")
    parser.add_argument("--dt",     type=int,   default=2,   help="Paso temporal (seg)")
    parser.add_argument("--seed",   type=int,   default=42,  help="Semilla aleatoria")
    parser.add_argument("--output", type=str,   default=r"C:\Users\tito_\project-ia-ml\data\raw\motor_data.csv",
                        help="Ruta de salida del CSV")
    args = parser.parse_args() # Se define args para almacenar los argumentos ingresados por el usuario

    print(f"Simulando {args.hours}h de operación con dt={args.dt}s")
    df = simulate(duration_hours=args.hours, dt_seconds=args.dt, seed=args.seed)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Datos guardados en: {out_path}  ({len(df):,} filas)")

    print_summary(df) # Imprime resumen estadístico y distribución de fallas


if __name__ == "__main__": # Ejecutar la función
    main()
