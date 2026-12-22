"""XGBoost baseline for the TabFormer Kumo-vs-XGBoost comparison (reference recipe, CPU).

Runs in its own process: XGBoost's OpenMP runtime crashed the notebook kernel when it shared
a process with PyTorch's (loaded by Kumo). Writes the test scores and metrics next to the data.

    .venv/bin/python run_xgb_baseline.py data/tabformer_balanced
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OrdinalEncoder

RANDOM_STATE = 42
FEATURE_COLS = ['User', 'Card', 'Year', 'Month', 'Day', 'Hour', 'Amount', 'Use Chip',
                'Merchant Name', 'Merchant City', 'Merchant State', 'Zip', 'MCC']
XGB_PARAMS_HPO = {
    'n_estimators': 400, 'max_depth': 8, 'learning_rate': 0.0023, 'colsample_bytree': 0.95,
    'min_child_weight': 12, 'subsample': 0.673, 'reg_alpha': 0.01, 'reg_lambda': 0.001,
    'random_state': RANDOM_STATE,
}


def main(base: Path) -> None:
    xgb_dir = base / 'xgb'
    print('xgboost:', xgb.__version__, flush=True)
    train = pd.read_parquet(xgb_dir / 'train_balanced.parquet')
    val = pd.read_parquet(xgb_dir / 'val_eval.parquet')
    test = pd.read_parquet(xgb_dir / 'test_eval.parquet')
    for name, d in [('train', train), ('val', val), ('test', test)]:
        print(f'{name:<6}{len(d):>10,} rows  fraud {d._target.sum():>6,} ({d._target.mean():.4%})',
              flush=True)

    pre = make_column_transformer(
        (OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1),
         make_column_selector(dtype_include=['object', 'category'])),
        remainder='passthrough',
    )
    X_train = pre.fit_transform(train[FEATURE_COLS])
    X_val, X_test = pre.transform(val[FEATURE_COLS]), pre.transform(test[FEATURE_COLS])
    y_train, y_val, y_test = (d['_target'].to_numpy() for d in (train, val, test))

    t0 = time.time()
    clf = xgb.XGBClassifier(**XGB_PARAMS_HPO, scale_pos_weight=1.0, tree_method='hist',
                            device='cpu', early_stopping_rounds=20, eval_metric='auc')
    clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=50)
    print(f'XGBoost train time: {time.time() - t0:.1f}s (best_iteration={clf.best_iteration})',
          flush=True)

    val_prob = clf.predict_proba(X_val)[:, 1]
    test_prob = clf.predict_proba(X_test)[:, 1]
    metrics = {
        'val_auroc': roc_auc_score(y_val, val_prob), 'val_ap': average_precision_score(y_val, val_prob),
        'test_auroc': roc_auc_score(y_test, test_prob),
        'test_ap': average_precision_score(y_test, test_prob),
        'best_iteration': int(clf.best_iteration),
    }
    pd.DataFrame({'trans_id': test['trans_id'].to_numpy(), 'xgb_prob': test_prob,
                  'label': y_test}).to_parquet(base / 'xgb_test_scores.parquet', index=False)
    (base / 'xgb_metrics.json').write_text(json.dumps(metrics, indent=2))
    print(f"XGBoost val  AUROC {metrics['val_auroc']:.4f} | AP {metrics['val_ap']:.4f}")
    print(f"XGBoost test AUROC {metrics['test_auroc']:.4f} | AP {metrics['test_ap']:.4f}")


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
