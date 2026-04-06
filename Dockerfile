# ─────────────────────────────────────────────────────────────
#  AdaptiveML — Hadoop + AI + Docker Adaptive Training System
#  Team 16 – Team D
#  Base: Ubuntu 22.04 LTS
# ─────────────────────────────────────────────────────────────
FROM ubuntu:22.04

LABEL maintainer="AdaptiveML Team 16"
LABEL description="Adaptive ML Training Monitor — HDFS block-by-block training"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Install system packages
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3.11-dev \
    python3-pip \
    lm-sensors \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Make python3 → python3.11
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

WORKDIR /app

# Install Python dependencies (includes hdfs for WebHDFS)
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy application files
COPY app.py .
COPY templates/ templates/

# Create upload/output directories
RUN mkdir -p uploads outputs

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:5000/ || exit 1

CMD ["python3", "app.py"]
