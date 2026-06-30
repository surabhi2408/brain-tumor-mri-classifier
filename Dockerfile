FROM python:3.11-slim

# OpenCV needs these system libraries to load at runtime; curl is used by HEALTHCHECK.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY app.py .

# saved_models/ is mounted as a volume at runtime so trained
# checkpoints don't need to be baked into the image.
RUN mkdir -p saved_models outputs/confusion_matrix outputs/plots outputs/gradcam outputs/predictions logs

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
