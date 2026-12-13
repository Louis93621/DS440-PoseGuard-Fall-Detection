FROM python:3.12-slim-bookworm AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

FROM base AS dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 libportaudio2 && \
    rm -rf /var/lib/apt/lists/*
COPY requirements-runtime.txt .
RUN python -m pip install -r requirements-runtime.txt && python -m pip check
RUN groupadd --gid 10001 poseguard && useradd --uid 10001 --gid 10001 --no-create-home poseguard \
    && install -d -o 10001 -g 10001 /var/lib/poseguard

FROM base AS trainer
COPY requirements.txt requirements-edge.txt ./
RUN python -m pip install -r requirements-edge.txt
COPY . .
RUN python train_fallvision_baseline_tqdm.py --data_root sample_data --output_dir /tmp/sample && \
    python -m poseguard_edge.export --artifacts /tmp/sample --registry /payload/models --version demo-v1 && \
    python -m poseguard_edge.registry --registry /payload/models activate demo-v1 && \
    mkdir /payload/app && cp sample_data/Fall/Bed/B_D_0001.mp4 /payload/app/demo.mp4

FROM scratch AS code
COPY site/fonts/ /site/fonts/
COPY poseguard_backend/ /poseguard_backend/
COPY poseguard_product/ /poseguard_product/
COPY poseguard_edge/__init__.py poseguard_edge/runtime.py poseguard_edge/registry.py /poseguard_edge/

FROM dependencies AS runtime
ENV HOME=/tmp MPLCONFIGDIR=/tmp/matplotlib
COPY --from=code --chown=10001:10001 / /app/
USER 10001:10001
EXPOSE 8010
HEALTHCHECK --interval=10s --timeout=4s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health/live', timeout=3).close()"]
ENTRYPOINT ["python", "poseguard_backend/main.py"]
CMD ["--camera-index", "0", "--registry", "/models", "--host", "0.0.0.0", "--events-db", "/var/lib/poseguard/events.db", "--alert-log", "/var/lib/poseguard/alerts.jsonl"]

FROM runtime AS demo
COPY --from=trainer --chown=10001:10001 /payload/ /
CMD ["/app/demo.mp4", "--registry", "/models", "--host", "0.0.0.0", "--target-fps", "30", "--preserve-frames", "--events-db", "/var/lib/poseguard/events.db", "--alert-log", "/var/lib/poseguard/alerts.jsonl"]
