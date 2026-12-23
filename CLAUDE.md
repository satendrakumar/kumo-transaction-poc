# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A proof of concept comparing three approaches to tabular and relational prediction:

- the local Kumo graph SDK (`kumo.engine`)
- NVIDIA's pretrained in-context tabular model KumoTabular (the `sdm` package, `structured-data-models`)
- an XGBoost baseline

The work is mostly Jupyter notebooks plus a few standalone scripts. `src/kumo_transaction_poc` is an empty uv scaffold; nothing imports it.

## Environment and commands

- **Python:** use uv only (Python 3.12, locked in `uv.lock`). Add dependencies with `uv add <pkg>`, never pip or a requirements.txt. Run things with `uv run ...`. JupyterLab is a project dependency: `uv run jupyter lab`.
- **Kumo scripts** read their paths from environment variables (see README.md):
  - `KUMO_SCRATCH`: Kumo working directory, `kumo-scratch/`
  - `ADVENTUREWORKS_SOURCE` and `ADVENTUREWORKS_DATA`: the AdventureWorks CSV folders
  - Smoke test: `KUMO_SCRATCH=$PWD/kumo-scratch uv run python env_test.py`. It checks kumo.engine, torch (MPS on Mac) and PyG.
- **Headless notebook run:** `uv run jupyter nbconvert --to notebook --execute <nb>.ipynb --ExecutePreprocessor.timeout=-1`
- **Tests:** there is no test suite or linter config. Verification is done by running notebooks and comparing their outputs (see Data below).

## TabFormer pipeline (the main work)

The source is `data/transactions.tgz`, which holds `card_transaction.v1.csv` (24.4M rows). `data/` is gitignored, and neither the data nor the model outputs go into git or the Docker image.

1. **Prep.** `tabformer_data_prep.ipynb` and `prepare_tabformer_balanced.py` both write `data/tabformer_balanced/`, and their output must stay identical.
   - The notebook is a low-memory streaming version: its peak is about 7–9 GB, where the script runs out of memory on 15 GB machines. Its final cell checks every output file column by column against a reference folder.
   - Both follow NVIDIA-AI-Blueprints `01_dataset_baseline.ipynb`: a temporal 80/10/10 split; a 1M balanced training set; 100k stratified val and test sets; seed 42; rows kept in source file order.
   - When you change either one, keep the RNG draws and row order identical, then confirm the compare cell still reports all files identical.
   - Outputs:
     - `xgb/`: train, val and test parquet with the 13 features plus `_target`.
     - `labels/labels.parquet`: ENTITY1, TARGET1, TIMESTAMP and SPLIT (0 train, 1 val, 2 test).
     - `kumo_full/`: transactions, users, cards and merchants, with full history.
     - `kumo_sample/`: only the sampled transactions.
   - `prepare_tabformer_1m.py` is an older variant that builds `data/tabformer_latest_1m` from the latest 1M rows.
2. **`run_xgb_baseline.py <data_dir>`** runs the reference XGBoost recipe in about 3 s. It writes `xgb_test_scores.parquet` and `xgb_metrics.json` into the data folder.
3. **`tabformer_kumo_vs_xgboost.ipynb`** compares Kumo and XGBoost: Kumo GNN via `FileConnector` → `Graph` → `Trainer.fit`/`predict`, against XGBoost on the same rows, with a bootstrap of the difference.
   - On macOS, sklearn, xgboost and torch each bring their own libomp, and loading them together in one kernel segfaults or deadlocks. That's why the notebook runs XGBoost as a subprocess through `run_xgb_baseline.py` and computes AUROC and AP with numpy. Keep sklearn and xgboost out of any kernel that loads Kumo or torch.
   - Known issue: `SOURCE_DIR` points at `kumo_sample`. Its training fraud rows have their previous card transaction kept, while normal rows mostly don't, so the GNN learns a sampling artifact: train AUROC is about 0.99, test about 0.79. Use `kumo_full`, or sample by card, for a fair comparison.
4. **`tabformer_kumo_tabular.ipynb`** runs KumoTabular in-context classification on `xgb/` data.
   - Settings are overridable through `KT_DATA_DIR`, `KT_CONTEXT_ROWS`, `KT_MODEL_SIZE` (small, medium or large), `KT_NUM_ESTIMATORS` and `KT_PREDICT_BATCH`.
   - It uses one disjoint stratified context per estimator, stacked into `[E, R, D]`, and calls `fit(..., num_estimators=None)`. The query is expanded to `[E, R, D]`, and the model returns averaged `[R, 2]` probabilities.

### sdm (KumoTabular) gotchas

- `predict` returns a `TableTensor`. Get the positive-class probability with `.to_pandas()['1']`, not with tensor indexing.
- On MPS or CUDA, create the generator on the device: `torch.Generator(device=device)`.
- With per-estimator contexts, the query must have the same estimator dimension as the context. Otherwise it fails with "DropConstantColumns must be fitted with the same number of ensemble members".
- The model was pretrained for up to about 60k context rows and 100 columns. Checkpoints come from Hugging Face `nvidia/Kumo-Tabular`.

## AdventureWorks (Kumo SDK examples)

- `customer_order_90d_train.ipynb` predicts whether each customer orders within 90 days: a temporal binary classification, trained and predicted in one process.
- `adventure_graph.py` and `validate.py` are small graph-construction checks against `adventureworks-inputs/`.
- `linux-local-examples/` is the vendor's reference bundle. It's useful for `kumo.engine` API patterns; don't edit it.

## Docker image (for an air-gapped H200)

- Build with `docker build -t kumo-poc:latest .`. `.dockerignore` is an allowlist, so add any new notebook or script there and to the Dockerfile's `COPY` line.
- PyTorch is the CUDA 13 wheel build, with CUDA libraries from the wheels and no CUDA base image. The host needs NVIDIA driver 580 or newer and the NVIDIA Container Toolkit.
- KumoTabular checkpoints for all three sizes are baked into `HF_HOME=/opt/hf`, and `HF_HUB_OFFLINE=1` is set at run time. gcc is installed because Triton compiles its launcher on first CUDA use.
- Data is mounted at `/workspace/data`, and executed notebooks go to `/workspace/outputs`. `docker/entrypoint.sh` provides these modes:
  - `lab`: JupyterLab on port 8888.
  - `run <nb>`: run a notebook headless.
  - `check`: GPU, packages and offline model load.
  - Anything else: runs as a command.
- Test with the network off, as in production. Examples:
  - `docker run --rm --gpus all --network none kumo-poc:latest check`
  - `docker run --rm --network none -v "$PWD/data:/workspace/data" -v "$PWD/outputs:/workspace/outputs" kumo-poc:latest run tabformer_data_prep.ipynb`
- Never copy `.env` or keys into the image.
