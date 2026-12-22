# Linux local Python examples

Run an AdventureWorks workflow from local files: prepare inputs, fit a repeat-order
model, write predictions and embeddings, then reload the saved model in a new
Python process. Optional examples predict 90-day order counts, whether a customer
orders again, which order channels occur, which products a customer may purchase,
or three 30-day order counts per customer.
These short runs check execution, not model quality or hardware capacity.

## Prerequisites

Complete the Linux setup instructions accompanying this bundle. These examples
use the local Python API and must not be combined with legacy Kumo Studio calls.
The bundle contains example code only, not Kumo packages, model files, source
datasets, or credentials.

Set `KUMO_ENV` to the installed Python environment. Replace every `/path/to/...`
value below. Scratch and prepared inputs belong in separate directories on local
storage. Retain outputs on storage whose lifetime meets your requirements. Do not
nest input, scratch, prepared, or output directories inside one another.

## Obtain and validate the data

The downloader retrieves four official AdventureWorks OLTP extracts from
Microsoft's `sql-server-samples` repository. It uses the Python standard library
and does not create credentials or configure a Kumo connector.

From the extracted bundle directory, choose new sibling directories:

```bash
export ADVENTUREWORKS_SOURCE=/path/to/adventureworks-source
export ADVENTUREWORKS_DATA=/path/to/adventureworks-inputs
"$KUMO_ENV/bin/python" download_adventureworks.py "$ADVENTUREWORKS_SOURCE"
"$KUMO_ENV/bin/python" prepare_adventureworks.py \
  "$ADVENTUREWORKS_SOURCE" "$ADVENTUREWORKS_DATA"
```

The download verifies fixed SHA-256 checksums before accepting the four files.
A checksum mismatch means the data differs from the tested sample. Keep the
error and obtain the matching sample; do not remove the check to proceed.
The preparation step selects the walkthrough columns and checks primary keys,
four foreign-key relationships and dates before making independent input
copies. Expect 19,820 customers, 504 products, 31,465 order headers, and 121,317
order details. The script copies each order's customer identifier onto its detail
rows after validating the header lookup. It does not change source identifiers.

## Train and write repeat-order predictions

This command creates independent Parquet copies, retains observed repeat-order
labels for twenty customers separately, trains one
experiment for one epoch with at most three training steps, and writes predictions,
embeddings, a published model, and external scoring results. Evaluation may use
more batches than the plan's requested validation/test limits.

Choose new prepared and output directories. The holdout labels are used only
for external scoring during this training example.

```bash
export KUMO_PREDICTION_INPUT=/path/to/local-storage/adventureworks-parquet
export KUMO_SCRATCH=/path/to/local-storage/adventureworks-prediction-scratch
export KUMO_PREDICTION_OUTPUT=/path/to/retained-results/adventureworks-run-01
"$KUMO_ENV/bin/python" adventureworks_predict.py \
  --input-dir "$ADVENTUREWORKS_DATA" \
  --prepared-dir "$KUMO_PREDICTION_INPUT" \
  --scratch-dir "$KUMO_SCRATCH" \
  --output-dir "$KUMO_PREDICTION_OUTPUT"
```

The prediction population contains customers with an order in the preceding
365 days. Each customer has one binary repeat-order result and one finite
embedding vector. Row counts, embedding width, and numerical results can vary.
The script checks output readback, per-user probabilities, input-file checksums,
and independent model publication. Its deliberate pre-fit prediction probe
records the expected refusal in `unfitted-error.json` before fitting.

Do not run this Python script with optimization flags such as `-O`, which disable
its assertions. A nonzero exit means the example did not complete; inspect the
error and use new output/prepared directories for another attempt.

## Reload and predict in a new process

Keep the complete published `model/` bundle. Reload does not require
`holdout-labels.parquet` or other outputs from the training run.
Provide compatible prepared inputs with the same graph schema, relationships,
and query fields. You can use a new local scratch directory. Load only
models from a publisher you trust. Checksums detect corruption, not publisher
identity.

The preceding training process exits on completion. Run this separate command
with `KUMO_PREDICTION_INPUT` set to the compatible inputs,
`KUMO_PREDICTION_OUTPUT` set to the directory containing the retained `model/` bundle, and
`KUMO_SCRATCH` set to available local storage. Choose a new output directory:

```bash
export KUMO_RELOAD_OUTPUT=/path/to/retained-results/adventureworks-reload-01
"$KUMO_ENV/bin/python" adventureworks_reload.py
```

Expect one prediction row and one embedding vector per selected customer. This script does not
train. It checks saved output readback, current selected customer IDs, probabilities,
and finite embedding vectors without requiring the original holdout customers.
Repeat with a different `KUMO_RELOAD_OUTPUT` each time. Prevent overlapping
invocations against the same scratch directory. A Linux scheduler can launch
this command with an absolute script path and all four variables; this bundle
does not install a recurring job.

Reload builds a compatible snapshot from the supplied inputs. The model bundle
does not contain source data, a graph snapshot, or scratch files. Updated data
can be scored when it preserves the required schema, identifiers, relationships,
and query fields. The selected customer population can change. Set
`KUMO_PREDICTION_TIME` to a timezone-free UTC timestamp for the new prediction
window; the default is `2025-03-31T00:00:00`.
Separate runs may produce slightly different values.

## Optional temporal regression

This independent example uses the original prepared CSV inputs, a separate
scratch directory, and a new output directory. It checks 90-day order-count
labels, selects built-in MAE/MSE/RMSE metrics, fits a short model, and predicts
customer counts at June 30, 2025 (a timezone-free datetime interpreted as UTC).
There are no observed labels for that future window in the sample, so the output
is an execution check rather than a quality score.

```bash
"$KUMO_ENV/bin/python" adventureworks_temporal.py \
  --input-dir "$ADVENTUREWORKS_DATA" \
  --scratch-dir /path/to/local-storage/adventureworks-temporal-scratch \
  --output-dir /path/to/retained-results/adventureworks-temporal-01
```

The regression output columns are `ENTITY`, `TIMESTAMP`, and `TARGET_PRED`.
The repeat-order reload script is specific to the binary task and must not be pointed
at this temporal model.

## Optional binary classification

Use the same original prepared CSV inputs with separate scratch and output directories.
This example predicts whether each active customer orders in the next 90 days and trains once for one epoch with at most three training steps.
It writes predictions at each of three explicit probability thresholds: `0.0`, `0.5`, and `1.0`.

```bash
"$KUMO_ENV/bin/python" adventureworks_binary.py \
  --input-dir "$ADVENTUREWORKS_DATA" \
  --scratch-dir /path/to/local-storage/adventureworks-binary-scratch \
  --output-dir /path/to/retained-results/adventureworks-binary-01 \
  --prediction-time 2025-06-30T00:00:00
```

Outputs contain `ENTITY`, `TIMESTAMP`, `TARGET_PRED`, `False_PROB`, and `True_PROB`.
A prediction is true only when `True_PROB` is strictly greater than the threshold; equality is false.
The API requires an explicit threshold and does not choose `0.5` for you.
Separate inference calls may produce slightly different probabilities.
There are no observed outcomes for this future window, so the short fit and chosen thresholds are execution checks, not a quality or business-policy recommendation.
The repeat-order reload script can reload this binary model when its retained inputs and prediction time match.

## Optional multilabel classification

Use the original prepared CSV inputs with separate scratch and output directories.
This example predicts whether each active customer will order online, offline, or both in the next 90 days.
It checks the historical label sets, then trains one experiment for one epoch with at most three training steps.

```bash
"$KUMO_ENV/bin/python" adventureworks_multilabel.py \
  --input-dir "$ADVENTUREWORKS_DATA" \
  --scratch-dir /path/to/local-storage/adventureworks-multilabel-scratch \
  --output-dir /path/to/retained-results/adventureworks-multilabel-01 \
  --prediction-time 2025-06-30T00:00:00
```

Expect one row for each returned customer and each of the offline (`0`) and online (`1`) classes.
Columns are `ENTITY`, `TIMESTAMP`, `PREDICTED`, `CLASS`, and `SCORE`.
Each score describes a separate class; the four scores do not need to sum to one.
`PREDICTED` is a decision for that class, not a single winner or the true label.
Do not supply `binary_classification_threshold` for this task; the local API rejects it.
The example also checks that this refusal preserves the saved prediction file.
No observed outcomes are available for the future prediction window, and this short fit does not establish quality.
The repeat-order reload script must not be pointed at this multilabel model.

## Optional product recommendations

Use the original prepared CSV inputs with separate scratch and output directories.
This example predicts which products each customer will purchase in the next 90 days.
It checks the historical label sets, then trains one experiment for one epoch with at most three training steps.

```bash
"$KUMO_ENV/bin/python" adventureworks_link.py \
  --input-dir "$ADVENTUREWORKS_DATA" \
  --scratch-dir /path/to/local-storage/adventureworks-links-scratch \
  --output-dir /path/to/retained-results/adventureworks-links-01 \
  --prediction-time 2025-06-30T00:00:00
```

Expect five distinct product candidates for each returned customer.
Columns are `ENTITY`, `TIMESTAMP`, `CLASS`, and `SCORE`.
`CLASS` contains a product identifier; higher scores rank products ahead of lower scores for the same customer and time.
These scores are not guaranteed probabilities and do not need to sum to one.
The script sets `num_classes_to_return=5` explicitly; the query's `RANK TOP 5` does not establish the inference default.
Zero or a negative inference limit is invalid for this task.
The source data has no observed outcomes for this future window, and this short fit does not establish recommendation quality.
The repeat-order reload script must not be pointed at this recommendation model.

## Optional static product recommendations

Rank product relationships without a future time window using the original prepared CSV inputs.
The separate `adventureworks_static_link.py` selects order columns without timestamps and preserves the four graph relationships, including the direct order detail to customer relationship required by the query.
Removing the temporal query window alone is insufficient while the graph still declares a time column.
Choose new scratch and output directories:

```bash
export KUMO_STATIC_LINK_SCRATCH=/path/to/local-storage/adventureworks-static-link-scratch
export KUMO_STATIC_LINK_OUTPUT=/path/to/retained-results/adventureworks-static-link-01
"$KUMO_ENV/bin/python" adventureworks_static_link.py fit \
  --input-dir "$ADVENTUREWORKS_DATA" \
  --scratch-dir "$KUMO_STATIC_LINK_SCRATCH" \
  --output-dir "$KUMO_STATIC_LINK_OUTPUT" \
  --num-classes-to-return 5
```

The example checks the complete customer-product label sets, then fits one experiment for one epoch with at most three training steps.
Training, validation, and test hold out individual relationships, not users or future time windows.
The complete generated table is not the training split, and fit regenerates its own tables.
Changing the inspected file does not establish custom label or split control.
Expect a saved `model/` and five predictions per returned customer with exactly `ENTITY`, `CLASS`, and `SCORE`.
Static output has no prediction timestamp; the epoch timestamp in generated intermediate tables is a placeholder.
Scores are ranking values, not guaranteed probabilities, and the example does not guarantee exclusion of previously purchased products or recommendation quality.

After fitting exits, keep the trusted model and provide compatible inputs with the same graph schema and query fields. The prediction process can use new local scratch:

```bash
export KUMO_STATIC_LINK_RELOAD=/path/to/retained-results/adventureworks-static-link-reload-01
"$KUMO_ENV/bin/python" adventureworks_static_link.py predict \
  --input-dir "$ADVENTUREWORKS_DATA" \
  --scratch-dir "$KUMO_STATIC_LINK_SCRATCH" \
  --model-dir "$KUMO_STATIC_LINK_OUTPUT/model" \
  --output-dir "$KUMO_STATIC_LINK_RELOAD" \
  --num-classes-to-return 5
```

This mode does not train.
The script checks identifier membership, five distinct candidates per customer, finite descending scores, and matching saved Parquet.
It also checks that the public API rejects zero and negative candidate counts while preserving the successful output.
Use a new output directory for each invocation and prevent overlap against the same scratch.
Reload builds a compatible snapshot from the supplied inputs and does not require the training scratch directory.
The model bundle does not contain source data or a graph snapshot.
Separate processes may produce slightly different scores.

## Optional three-window forecasting

AdventureWorks contains approximately three years of order history. The prepare
mode validates that range and copies the four prepared tables without modifying
or synthesizing rows. Keep `adventureworks_temporal.py` next to this script
because it provides the shared graph helper.

```bash
export KUMO_FORECAST_INPUT=/path/to/local-storage/adventureworks-forecast-inputs
export KUMO_FORECAST_SCRATCH=/path/to/local-storage/adventureworks-forecast-scratch
export KUMO_FORECAST_OUTPUT=/path/to/retained-results/adventureworks-forecast-01
"$KUMO_ENV/bin/python" adventureworks_forecast.py prepare \
  --input-dir "$ADVENTUREWORKS_DATA" \
  --prepared-dir "$KUMO_FORECAST_INPUT"
"$KUMO_ENV/bin/python" adventureworks_forecast.py fit \
  --input-dir "$KUMO_FORECAST_INPUT" \
  --scratch-dir "$KUMO_FORECAST_SCRATCH" \
  --output-dir "$KUMO_FORECAST_OUTPUT"
```

The fit uses one experiment, one epoch, and at most three training steps, with
MAE/MSE/RMSE metrics. Evaluation can exceed the requested validation/test batch
limits. It publishes a model and writes three rows for each returned customer.
Output contains `ENTITY`, `TIMESTAMP`, `ANCHOR_TIMESTAMP`, and `TARGET_PRED`.
The anchor is June 30, 2025; the three horizons begin 30 days apart. Both
generation and inference receive the same timezone-free Python
`datetime`, interpreted as UTC. Predictions are checked for finite values,
correct customer IDs, horizons and anchors, and matching Parquet readback.

The script imports `MetadataField` from `kumoapi.jobs` and sets `extra_fields=[MetadataField.ANCHOR_TIMESTAMP]` in `PredictionOutputConfig` to include the anchor required by its checks.
Without this metadata selection, the default forecast output contains `ENTITY`, `TIMESTAMP`, and `TARGET_PRED`, but omits `ANCHOR_TIMESTAMP`.
No observed future outcomes are available for scoring these predictions.

After the fit exits, run a fresh process without retraining:

```bash
"$KUMO_ENV/bin/python" adventureworks_forecast.py predict \
  --input-dir "$KUMO_FORECAST_INPUT" \
  --scratch-dir "$KUMO_FORECAST_SCRATCH" \
  --model-dir "$KUMO_FORECAST_OUTPUT/model" \
  --output-dir /path/to/retained-results/adventureworks-forecast-reload-01
```

Retain the trusted saved model and provide compatible inputs with the same graph
schema and query fields. You can choose new local scratch for the prediction
process. Use a new output directory for each run, and do not overlap processes
against the same scratch. The model bundle does not contain source data or a
graph snapshot. Updated data can be scored when it remains compatible.
The repeat-order reload script must not be pointed at this forecasting model.

## Bundle integrity

`SHA256SUMS` lists every script and this README. From the extracted directory,
run `sha256sum -c SHA256SUMS` to detect changes during transfer. This check does
not authenticate the publisher. Dataset checksums are separately pinned in the
downloader. Follow the accompanying Linux guides for API explanations, setup,
source-build dependencies, persistence limits, and troubleshooting.
