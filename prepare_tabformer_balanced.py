"""Prepare TabFormer for a Kumo vs XGBoost comparison, following
NVIDIA-AI-Blueprints/transaction-foundation-model 01_dataset_baseline.ipynb on the full 24M rows:

  1. strip column names; date from Year/Month/Day
  2. temporal 80/10/10 split by cumulative daily transaction counts
  3. Hour from Time; Amount as float ($ and , removed); _target = 'Is Fraud?' in ('Yes', '1')
  4. train: 1M balanced sample = all train fraud (capped at 10%) + sampled normal, seed 42
     val / test: 100k stratified subsets of the val / test splits (fraud rate preserved), seed 42

Rows keep the source file order, as the reference's cuDF read does, so the seeded samples follow
the same procedure. Kumo additions, derived from existing columns only (no values invented):
  - trans_id   : the row's 0-based position in card_transaction.v1.csv
  - trans_time : Year-Month-Day Time as one timestamp
  - card_id    : User * 100 + Card, unique across users
  - users / cards / merchants : the distinct keys found in the transactions

Outputs (under OUT_DIR, which must not exist yet):
  xgb/train_balanced.parquet, xgb/val_eval.parquet, xgb/test_eval.parquet
        trans_id + the reference's 13 features + _target
  labels/labels.parquet   ENTITY1 (trans_id), TARGET1, TIMESTAMP (trans_time), SPLIT 0/1/2
        one row per sampled transaction: the exact rows both models train and test on
  kumo_full/{transactions,users,cards,merchants}.parquet     every transaction (full history)
  kumo_sample/{transactions,users,cards,merchants}.parquet   only the sampled transactions

Usage: python prepare_tabformer_balanced.py data/transactions.tgz data/tabformer_balanced
"""
import io
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from sklearn.model_selection import train_test_split

ARCHIVE, OUT_DIR = Path(sys.argv[1]), Path(sys.argv[2])
MEMBER = 'card_transaction.v1.csv'
TRAIN_RATIO, VAL_RATIO = 0.8, 0.1
BALANCED_TRAIN_SIZE = 1_000_000
EVAL_SAMPLES = 100_000
RANDOM_STATE = 42
FEATURE_COLS = ['User', 'Card', 'Year', 'Month', 'Day', 'Hour', 'Amount', 'Use Chip',
                'Merchant Name', 'Merchant City', 'Merchant State', 'Zip', 'MCC']

if OUT_DIR.exists():
    sys.exit(f'{OUT_DIR} already exists; choose a new directory.')
np.random.seed(RANDOM_STATE)
t0 = time.time()


def log(msg):
    print(f'[{time.time() - t0:6.0f}s] {msg}', flush=True)


# --- Load (source file order) ------------------------------------------------------------
with tarfile.open(ARCHIVE, 'r:gz') as tf:
    raw = tf.extractfile(MEMBER)
    table = pacsv.read_csv(raw, convert_options=pacsv.ConvertOptions(
        column_types={'Time': pa.string(), 'Amount': pa.string(), 'Errors?': pa.string(),
                      'Is Fraud?': pa.string(), 'Zip': pa.float64()}))
df = table.to_pandas()
del table
df.columns = [c.strip() for c in df.columns]
df['trans_id'] = np.arange(len(df), dtype=np.int64)
total_fraud = int((df['Is Fraud?'] == 'Yes').sum())
log(f'loaded {len(df):,} rows x {df.shape[1] - 1} columns; fraud {total_fraud:,} '
    f'({total_fraud / len(df):.4%}); years {df.Year.min()}..{df.Year.max()}')

# --- 2. Temporal split (reference cells 12-14) -------------------------------------------
df['date'] = pd.to_datetime(df['Year'].astype(str) + '-' + df['Month'].astype(str).str.zfill(2)
                            + '-' + df['Day'].astype(str).str.zfill(2), format='%Y-%m-%d')


def find_cutoff_date(frame, target_ratio):
    daily = frame.groupby('date').size().sort_index().cumsum()
    return daily[daily >= daily.iloc[-1] * target_ratio].index[0]


train_cutoff = find_cutoff_date(df, TRAIN_RATIO)
test_cutoff = find_cutoff_date(df, TRAIN_RATIO + VAL_RATIO)
df['split'] = np.select([df['date'] < train_cutoff, df['date'] < test_cutoff], [0, 1], default=2)
log(f'train/val cutoff {train_cutoff.date()}; val/test cutoff {test_cutoff.date()}')

# --- 3. Preprocessing (reference cell 19) + Kumo columns ---------------------------------
df['Hour'] = df['Time'].str.split(':', n=1).str[0].astype(int)
df['Amount'] = df['Amount'].str.replace('$', '', regex=False).str.replace(',', '').astype(float)
df['_target'] = df['Is Fraud?'].isin(['Yes', '1']).astype(int)
df['trans_time'] = df['date'] + pd.to_timedelta(df['Hour'], unit='h') + pd.to_timedelta(
    df['Time'].str.split(':', n=1).str[1].astype(int), unit='m')
assert df['Card'].between(0, 99).all()
df['card_id'] = df['User'].astype(np.int64) * 100 + df['Card']

print(f"{'split':<6}{'rows':>12}{'fraud':>8}{'rate':>10}  first .. last date")
for s, name in enumerate(['train', 'val', 'test']):
    part = df.loc[df.split == s, ['date', '_target']]
    print(f'{name:<6}{len(part):>12,}{part._target.sum():>8,}{part._target.mean():>10.4%}  '
          f'{part.date.min().date()} .. {part.date.max().date()}', flush=True)
last_fraud = df.loc[df._target == 1, 'trans_time'].max()
log(f'last fraud in the data: {last_fraud}')

# --- 4. Samples (reference cell 22) -------------------------------------------------------
train_df = df[df.split == 0].reset_index(drop=True)
val_df = df[df.split == 1].reset_index(drop=True)
test_df = df[df.split == 2].reset_index(drop=True)


def create_balanced_train_sample(frame, target_col='_target', total_samples=1_000_000,
                                 random_state=42):
    np.random.seed(random_state)
    fraud_idx = frame.index[frame[target_col] == 1].tolist()
    normal_idx = frame.index[frame[target_col] == 0].tolist()
    n_fraud = min(len(fraud_idx), int(total_samples * 0.1))
    n_normal = min(len(normal_idx), total_samples - n_fraud)
    sampled_fraud = np.random.choice(fraud_idx, n_fraud, replace=False)
    sampled_normal = np.random.choice(normal_idx, n_normal, replace=False)
    sampled_idx = np.concatenate([sampled_fraud, sampled_normal])
    np.random.shuffle(sampled_idx)
    return frame.loc[sampled_idx]


def stratified_subsample(frame, target_col, n_samples, random_state=42):
    if n_samples >= len(frame):
        return frame
    _, sub = train_test_split(frame, test_size=n_samples, stratify=frame[target_col],
                              random_state=random_state)
    return sub


train_s = create_balanced_train_sample(train_df, total_samples=BALANCED_TRAIN_SIZE,
                                       random_state=RANDOM_STATE)
val_s = stratified_subsample(val_df, '_target', EVAL_SAMPLES, RANDOM_STATE)
test_s = stratified_subsample(test_df, '_target', EVAL_SAMPLES, RANDOM_STATE)
del train_df, val_df, test_df
for name, s in [('train_balanced', train_s), ('val_eval', val_s), ('test_eval', test_s)]:
    log(f'{name}: {len(s):,} rows, fraud {s._target.sum():,} ({s._target.mean():.4%})')

# --- Write --------------------------------------------------------------------------------
xgb_dir, labels_dir = OUT_DIR / 'xgb', OUT_DIR / 'labels'
full_dir, sample_dir = OUT_DIR / 'kumo_full', OUT_DIR / 'kumo_sample'
for d in (xgb_dir, labels_dir, full_dir, sample_dir):
    d.mkdir(parents=True)

for name, s in [('train_balanced', train_s), ('val_eval', val_s), ('test_eval', test_s)]:
    s[['trans_id'] + FEATURE_COLS + ['_target']].to_parquet(xgb_dir / f'{name}.parquet',
                                                            index=False)

sampled = pd.concat([train_s.assign(_s=0), val_s.assign(_s=1), test_s.assign(_s=2)])
assert sampled.trans_id.is_unique
labels = pd.DataFrame({'ENTITY1': sampled['trans_id'].to_numpy(),
                       'TARGET1': sampled['_target'].astype(np.int64).to_numpy(),
                       'TIMESTAMP': sampled['trans_time'].to_numpy(),
                       'SPLIT': sampled['_s'].astype(np.int64).to_numpy()})
labels.sort_values('ENTITY1').to_parquet(labels_dir / 'labels.parquet', index=False)
del train_s, val_s, test_s


def kumo_tables(frame, out):
    tx = pd.DataFrame({
        'trans_id': frame['trans_id'], 'card_id': frame['card_id'],
        'user_id': frame['User'].astype(np.int64),
        'merchant_id': frame['Merchant Name'].astype(np.int64),
        'trans_time': frame['trans_time'], 'amount': frame['Amount'],
        'use_chip': frame['Use Chip'], 'merchant_city': frame['Merchant City'],
        'merchant_state': frame['Merchant State'], 'zip': frame['Zip'],
        'mcc': frame['MCC'].astype(np.int64), 'errors': frame['Errors?'],
        'is_fraud': frame['_target'].astype(np.int64),
    })
    tx.to_parquet(out / 'transactions.parquet', index=False, row_group_size=1_000_000)
    pd.DataFrame({'user_id': np.sort(tx.user_id.unique())}).to_parquet(
        out / 'users.parquet', index=False)
    cards = tx[['card_id', 'user_id']].drop_duplicates().sort_values('card_id')
    assert cards.card_id.is_unique
    cards.to_parquet(out / 'cards.parquet', index=False)
    pd.DataFrame({'merchant_id': np.sort(tx.merchant_id.unique())}).to_parquet(
        out / 'merchants.parquet', index=False)
    log(f'{out.name}: {len(tx):,} transactions, {tx.user_id.nunique():,} users, '
        f'{len(cards):,} cards, {tx.merchant_id.nunique():,} merchants')


kumo_tables(sampled.sort_values('trans_id'), sample_dir)
del sampled
kumo_tables(df, full_dir)
for p in sorted(OUT_DIR.rglob('*.parquet')):
    print(f'wrote {p}  ({p.stat().st_size / 1e6:,.0f} MB)')
log('done')
