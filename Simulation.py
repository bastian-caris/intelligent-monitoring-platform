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
    0: "normal",
    1: "overheating",
    2: "imbalance",
    3: "bearing_fault",
    4: "overload",
}
