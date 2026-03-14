# Use a light Python image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements first for caching
COPY requirements.txt .

# Install system dependencies + Python packages
RUN apt-get update && apt-get install -y git gcc && \
    pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy the whole project
COPY . .

# Expose API and MLflow ports
EXPOSE 8000 5000

# Default command (API). MLflow will override in docker-compose
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]