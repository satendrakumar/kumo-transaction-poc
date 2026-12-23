export KUMO_SCRATCH=/Users/satendra/hdfc-workstation/kumo-transaction-poc/kumo-scratch
python env_test.py 


export ADVENTUREWORKS_SOURCE=/Users/satendra/hdfc-workstation/kumo-transaction-poc/adventureworks-source
export ADVENTUREWORKS_DATA=/Users/satendra/hdfc-workstation/kumo-transaction-poc/adventureworks-inputs


## Docker (GPU)

Requires an x86_64 host with NVIDIA driver 580+ and the NVIDIA Container Toolkit. Data is not in
the image: put `transactions.tgz` in `./data` and mount it. Models are baked in and load offline.

```bash
# build (or load an exported image: docker load < kumo-poc.tar.gz)
docker build -t kumo-poc:latest .
mkdir -p data outputs

# check GPU, packages and offline model load
docker run --rm --gpus all --network none kumo-poc:latest check

# JupyterLab on http://<host>:8888 (token is printed in the log)
docker run --rm --gpus all -p 8888:8888 \
  -v "$PWD/data:/workspace/data" -v "$PWD/outputs:/workspace/outputs" \
  kumo-poc:latest lab

# headless: prepare data (CPU, ~8-10 GB RAM), then KumoTabular on the GPU
docker run --rm --network none \
  -v "$PWD/data:/workspace/data" -v "$PWD/outputs:/workspace/outputs" \
  kumo-poc:latest run tabformer_data_prep.ipynb
docker run --rm --gpus all --network none \
  -v "$PWD/data:/workspace/data" -v "$PWD/outputs:/workspace/outputs" \
  -e KT_MODEL_SIZE=large -e KT_NUM_ESTIMATORS=4 -e KT_CONTEXT_ROWS=10000 -e KT_PREDICT_BATCH=2000 \
  kumo-poc:latest run tabformer_kumo_tabular.ipynb
```

Executed notebooks are written to `./outputs/<name>.executed.ipynb`. Use `--gpus '"device=0"'` to
pick one GPU. `KT_*` settings: `KT_DATA_DIR`, `KT_CONTEXT_ROWS`, `KT_MODEL_SIZE` (small / medium /
large), `KT_NUM_ESTIMATORS`, `KT_PREDICT_BATCH` (lower it if the GPU runs out of memory).