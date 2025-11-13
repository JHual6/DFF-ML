import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict

# --- 1. Cargar el Modelo ---
print("Cargando modelo 'tpot_modelo_horario.joblib'...")
MODEL_FEATURE_NAMES = []

try:
    model = joblib.load('tpot_modelo_horario.joblib')
    
    if hasattr(model, 'feature_names_in_'):
        MODEL_FEATURE_NAMES = model.feature_names_in_
        # ... (después de la línea MODEL_FEATURE_NAMES = ...)
        print("¡Modelo cargado exitosamente!")
        print(f"Features esperadas por el modelo: {list(MODEL_FEATURE_NAMES)}")
        
        # --- ¡AÑADE ESTAS LÍNEAS! ---
        print("\n--- ARQUITECTURA DEL MODELO ---")
        print(model)
        print("---------------------------------\n")
        # --- FIN ---
    else:
        raise Exception("El modelo cargado no contiene 'feature_names_in_'.")
        
except Exception as e:
    print(f"Error crítico al cargar el modelo: {e}")
    model = None

# --- 2. Definir Inputs de la API (¡MODIFICADO!) ---
# Ahora la API recibe la información de UNA SOLA HORA
class PredictionInput(BaseModel):
    fecha: str               # "YYYY-MM-DD"
    hora: int                # La hora a predecir (ej. 10, 11, 12)
    temperatura: float       # Temp de esa hora
    humedad: float           # Humedad de esa hora
    llovio: bool             # Llovió en esa hora?
    cantidad_velorios: int   # 0, 1, o 2 (constante para el día)
    desc_clima: str = "Soleado"

# --- 3. Función de Ingeniería de Características (Sin cambios) ---
def crear_features_para_hora(fecha_str: str, hora: int, clima_temp: float, clima_hum: float, clima_lluvia: bool, velorios: int, desc_clima: str) -> pd.DataFrame:
    """
    Crea el vector de características para una hora específica,
    usando los nombres que el modelo espera.
    """
    
    fecha = pd.to_datetime(fecha_str)
    
    hora_num = hora
    dia_semana_num = fecha.isoweekday() % 7
    dia_mes_num = fecha.day
    mes_num = fecha.month
    dia_sem_norm = dia_semana_num / 6.0
    hora_norm = hora_num / 23.0
    mes_dia_str = fecha.strftime('%m-%d')
    clima_map = {"Soleado": 0, "Nublado": 1, "Lluvia": 2, "Llovizna": 3, "Parcialmente Nublado": 4}
    desc_clima_num_val = clima_map.get(desc_clima, 0)

    # Diccionario con TODAS las features posibles
    features = {
        'Hora': hora_num, 'Dia_Mes': dia_mes_num, 'Dia_Semana_num': dia_semana_num,
        'Mes_num': mes_num, 'cantidad_velorio': velorios, 'temperatura_clima': clima_temp,
        'humedad_clima': clima_hum, 'lluvia_clima': 1 if clima_lluvia else 0,
        'desc_clima_num': desc_clima_num_val,
        'es_san_valentin': 1 if mes_dia_str == '02-14' else 0,
        'es_dia_madre': 1 if (mes_num == 5 and dia_semana_num == 0 and 8 <= dia_mes_num <= 14) else 0,
        'es_navidad': 1 if mes_dia_str == '12-25' else 0,
        'Hora_sin': np.sin(2 * np.pi * hora_norm),
        'Hora_cos': np.cos(2 * np.pi * hora_norm),
        'DiaSem_sin': np.sin(2 * np.pi * dia_sem_norm),
        'DiaSem_cos': np.cos(2 * np.pi * dia_sem_norm),
        # ... (agrega aquí cualquier otra feature de tu lista MODEL_FEATURE_NAMES) ...
    }
    
    df_features = pd.DataFrame(features, index=[0])
    
    # Filtrar el DataFrame
    try:
        final_df = df_features[MODEL_FEATURE_NAMES]
    except KeyError as e:
        print(f"--- ERROR DE DESAJUSTE ---")
        print(f"La API generó: {df_features.columns.tolist()}")
        print(f"El modelo esperaba: {MODEL_FEATURE_NAMES}")
        print(f"No se pudo generar la feature: {e}")
        raise e

    return final_df

# --- 4. Crear la App y el Endpoint (¡MODIFICADO!) ---
app = FastAPI(
    title="API de Predicción de Ventas - Florería (Por Hora)",
    description="Predice la venta para UNA hora específica."
)

@app.post("/predecir_hora", response_model=Dict)
async def predecir_hora(data: PredictionInput):
    """
    Recibe los datos de UNA hora y devuelve la predicción.
    """
    if not model:
        raise HTTPException(status_code=500, detail="Modelo no cargado.")

    try:
        # 1. Crear el vector de features (ahora es correcto)
        df_features = crear_features_para_hora(
            data.fecha,
            data.hora,
            data.temperatura,
            data.humedad,
            data.llovio,
            data.cantidad_velorios,
            data.desc_clima
        )
        
        # 2. Hacer la predicción
        prediccion_log = model.predict(df_features)[0]
        
        # 3. Revertir el logaritmo
        prediccion_clp = np.expm1(prediccion_log)
        
        if prediccion_clp < 0:
            prediccion_clp = 0
            
        return {
            "hora": f"{data.hora:02d}:00",
            "prediccion_clp": round(prediccion_clp, 2)
        }
        
    except Exception as e:
        print(f"Error al predecir para la hora {data.hora}:00 - {e}")
        # Devuelve un error si esta hora específica falla
        raise HTTPException(status_code=500, detail=f"Error al predecir: {e}")