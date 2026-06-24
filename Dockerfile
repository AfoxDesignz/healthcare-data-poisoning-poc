FROM pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

# Arbeitsverzeichnis festlegen
WORKDIR /app

# System-Abhängigkeiten updaten
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

# Python-Pakete installieren
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Den restlichen Code kopieren
COPY . .

# Befehl beim Starten
CMD ["python", "baseline.py"]