FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

WORKDIR /app

# System packages:
# - libreoffice: provides soffice for DOC/DOCX -> PDF conversion
# - libmagic1: required by python-magic
# - libgomp1: used by faiss/torch on many builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    libreoffice \
    libmagic1 \
    libgomp1 \
    libglib2.0-0 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

COPY . /app

# Ensure runtime folders exist
RUN mkdir -p /app/logs /app/media /app/db /app/faiss_store /app/data

EXPOSE 8080

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]