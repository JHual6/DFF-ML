# Usar una imagen oficial de Python
FROM python:3.10-slim

# --- ¡AQUÍ ESTÁ LA SOLUCIÓN! ---
# Instalar la librería GNU OpenMP (libgomp) que scikit-learn/tpot necesita
# para el procesamiento en paralelo.
RUN apt-get update && apt-get install -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# --- FIN DE LA SOLUCIÓN ---

# Establecer el directorio de trabajo dentro del contenedor
WORKDIR /app

# Copiar el archivo de requisitos e instalar las dependencias
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el resto de tu aplicación (api.py y el .joblib)
COPY . .

# Comando para iniciar la API
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]