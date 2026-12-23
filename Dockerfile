# Kumo transaction POC: KumoTabular (sdm), kumo-engine and XGBoost notebooks on an NVIDIA GPU.
#
# Self-contained for air-gapped use: every Python dependency (pinned by uv.lock) and the
# KumoTabular checkpoints (all sizes) are baked in; at run time Hugging Face is set offline.
# Data is not in the image: mount it at /workspace/data.
#
# PyTorch here is the CUDA 13 build, so the host needs NVIDIA driver 580 or newer and the
# NVIDIA Container Toolkit. CUDA libraries come from the Python wheels; no CUDA base image.
#
#   docker build -t kumo-poc:latest .
#   docker run --rm --gpus all -v "$PWD/data:/workspace/data" kumo-poc:latest run tabformer_kumo_tabular.ipynb

FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

# libgomp1: OpenMP runtime for XGBoost and scikit-learn; tini: signal handling for Jupyter;
# gcc + libc6-dev: Triton compiles its CUDA launcher with a C compiler on first GPU use
# (without one, sdm fails on CUDA with "Failed to find C compiler").
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 tini gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    HF_HOME=/opt/hf \
    PATH=/opt/venv/bin:$PATH

WORKDIR /workspace

# 1. Dependencies, exactly as locked (no project install: the notebooks are plain files).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-dev && rm -rf /root/.cache/uv

# 2. KumoTabular checkpoints for every size and task, into /opt/hf. Building the models runs
#    the same download code the notebook uses, so the cache layout is exactly what it expects.
RUN python - <<'EOF'
import sdm
for size in ('small', 'medium', 'large'):
    sdm.models.KumoTabular(task=None, size=size, device='cpu')
    print('cached KumoTabular', size, flush=True)
EOF

# 3. From here on, never reach the network for models (air-gapped behaviour, also on AWS).
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1

# 4. Notebooks, scripts and the entrypoint.
COPY *.ipynb run_xgb_baseline.py prepare_tabformer_balanced.py ./
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh && mkdir -p /workspace/data /workspace/outputs

EXPOSE 8888
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]
CMD ["lab"]
