# aws/dashboard/Dockerfile
# Streamlit dashboard container for AWS App Runner
# Serves the cloud-aware dashboard (reads DynamoDB + S3)

FROM python:3.11-slim

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install dependencies
COPY aws/dashboard/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy source files needed by the dashboard
COPY ml/fuzzy/ ./fuzzy/
COPY ml/pipeline/ ./pipeline/
COPY aws/dashboard/streamlit_app.py ./streamlit_app.py

# Streamlit config: disable auth prompt and set port
RUN mkdir -p ~/.streamlit && \
    echo "[server]\nheadless = true\nenableCORS = false\nport = 8501\n" > ~/.streamlit/config.toml

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0"]

