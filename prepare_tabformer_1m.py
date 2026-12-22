"""Prepare the latest-1M TabFormer subset for a Kumo vs XGBoost comparison.

Follows NVIDIA-AI-Blueprints/transaction-foundation-model 01_dataset_baseline.ipynb:
  - strip column names; Hour from Time; Amount as float ($ and , removed);
    target = 1 when 'Is Fraud?' is 'Yes' (or '1'), else 0
  - temporal 80/10/10 split by cumulative daily transaction counts
    (train: date < train_cutoff, val: train_cutoff <= date < test_cutoff, test: date >= test_cutoff)

Adds only what Kumo needs, all derived from existing columns (no values invented):
  - trans_id: 0..N-1, in chronological order (ties keep source row order)
  - trans_time: Year-Month-Day Time as one timestamp
  - card_id: User * 100 + Card (Card is 0..8 here), so a card is unique across users
  - users / cards / merchants tables: the distinct keys found in the transactions

Outputs (under OUT_DIR):
  kumo/transactions.parquet, kumo/users.parquet, kumo/cards.parquet, kumo/merchants.parquet
  labels/labels.parquet   ENTITY1, TARGET1, TIMESTAMP, SPLIT (0 train, 1 val, 2 test)
  xgb/transactions_xgb.parquet   trans_id, the reference's 13 features, _target, split

Usage: python prepare_tabformer_1m.py data/card_transaction_latest_1m.csv data/tabformer_latest_1m
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC, OUT_DIR = Path(sys.argv[1]), Path(sys.argv[2])
TRAIN_RATIO, VAL_RATIO = 0.8, 0.1
FEATURE_COLS = ['User', 'Card', 'Year', 'Month', 'Day', 'Hour', 'Amount', 'Use Chip',
                'Merchant Name', 'Merchant City', 'Merchant State', 'Zip', 'MCC']

if OUT_DIR.exists() and any(OUT_DIR.iterdir()):
    sys.exit(f'{OUT_DIR} already exists and is not empty; choose a new directory.')

df = pd.read_csv(SRC)
df.columns = [c.strip() for c in df.columns]
n = len(df)

# --- Reference preprocessing -------------------------------------------------------------
df['Hour'] = df['Time'].str.split(':', n=1).str[0].astype(int)
df['Amount'] = df['Amount'].str.replace('$', '', regex=False).str.replace(',', '').astype(float)
df['_target'] = df['Is Fraud?'].astype(str).isin(['Yes', '1']).astype(int)
df['date'] = pd.to_datetime(
    df['Year'].astype(str) + '-' + df['Month'].astype(str).str.zfill(2) + '-'
    + df['Day'].astype(str).str.zfill(2), format='%Y-%m-%d')


def find_cutoff_date(frame, target_ratio):
    daily = frame.groupby('date').size().sort_index().cumsum()
    return daily[daily >= daily.iloc[-1] * target_ratio].index[0]


train_cutoff = find_cutoff_date(df, TRAIN_RATIO)
test_cutoff = find_cutoff_date(df, TRAIN_RATIO + VAL_RATIO)
df['split'] = np.select([df['date'] < train_cutoff, df['date'] < test_cutoff], [0, 1], default=2)

# --- Kumo additions ----------------------------------------------------------------------
df['trans_time'] = pd.to_datetime(df['date'].dt.strftime('%Y-%m-%d') + ' ' + df['Time'],
                                  format='%Y-%m-%d %H:%M')
df = df.sort_values('trans_time', kind='stable').reset_index(drop=True)
df['trans_id'] = np.arange(n, dtype=np.int64)
assert df['Card'].between(0, 99).all()
df['card_id'] = df['User'].astype(np.int64) * 100 + df['Card']

kumo_dir, labels_dir, xgb_dir = OUT_DIR / 'kumo', OUT_DIR / 'labels', OUT_DIR / 'xgb'
for d in (kumo_dir, labels_dir, xgb_dir):
    d.mkdir(parents=True, exist_ok=True)

transactions = pd.DataFrame({
    'trans_id': df['trans_id'],
    'card_id': df['card_id'],
    'user_id': df['User'].astype(np.int64),
    'merchant_id': df['Merchant Name'].astype(np.int64),
    'trans_time': df['trans_time'],
    'amount': df['Amount'],
    'use_chip': df['Use Chip'],
    'merchant_city': df['Merchant City'],
    'merchant_state': df['Merchant State'],
    'zip': df['Zip'],
    'mcc': df['MCC'].astype(np.int64),
    'errors': df['Errors?'],
    'is_fraud': df['_target'].astype(np.int64),
})
transactions.to_parquet(kumo_dir / 'transactions.parquet', index=False)

users = pd.DataFrame({'user_id': np.sort(transactions['user_id'].unique())})
cards = (transactions[['card_id', 'user_id']].drop_duplicates()
         .sort_values('card_id').reset_index(drop=True))
merchants = pd.DataFrame({'merchant_id': np.sort(transactions['merchant_id'].unique())})
assert cards['card_id'].is_unique
users.to_parquet(kumo_dir / 'users.parquet', index=False)
cards.to_parquet(kumo_dir / 'cards.parquet', index=False)
merchants.to_parquet(kumo_dir / 'merchants.parquet', index=False)

labels = pd.DataFrame({
    'ENTITY1': df['trans_id'],
    'TARGET1': df['_target'].astype(np.int64),
    'TIMESTAMP': df['trans_time'],
    'SPLIT': df['split'].astype(np.int64),
})
labels.to_parquet(labels_dir / 'labels.parquet', index=False)

xgb_cols = ['trans_id'] + FEATURE_COLS + ['_target', 'split']
df[xgb_cols].to_parquet(xgb_dir / 'transactions_xgb.parquet', index=False)

# --- Report ------------------------------------------------------------------------------
print(f'rows: {n:,}; time range: {df.trans_time.min()} .. {df.trans_time.max()}')
print(f'train/val cutoff: {train_cutoff.date()}; val/test cutoff: {test_cutoff.date()}')
print(f"{'split':<6}{'rows':>10}{'fraud':>8}{'rate':>10}  first .. last")
for s, name in enumerate(['train', 'val', 'test']):
    part = df[df.split == s]
    print(f'{name:<6}{len(part):>10,}{part._target.sum():>8,}{part._target.mean():>10.4%}  '
          f'{part.trans_time.min()} .. {part.trans_time.max()}')
print(f'users: {len(users):,}; cards: {len(cards):,}; merchants: {len(merchants):,}')
for p in sorted(OUT_DIR.rglob('*.parquet')):
    print('wrote', p)
