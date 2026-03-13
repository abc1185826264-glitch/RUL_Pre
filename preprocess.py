
# -*- coding: utf-8 -*-
"""
preprocess.py
-------------
- 构建/读取特征 CSV（调用 io_utils.build_features_and_split）
- 输出：X_train, y_train, X_val, y_val, X_test, y_test, meta
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict
from config import CFG
from io_utils import build_features_and_split

def load_data(cfg: CFG):
    train_csv, test_csv = build_features_and_split(cfg)
    df_tr = pd.read_csv(train_csv)
    df_te = pd.read_csv(test_csv)

    # 训练->验证 再划分
    from sklearn.model_selection import StratifiedGroupKFold
    sgk = StratifiedGroupKFold(n_splits=int(round(1/(cfg.val_size+1e-9))), shuffle=True, random_state=cfg.random_state)
    y = df_tr['y'].values
    groups = df_tr['group'].astype(str).values
    idx_tr, idx_va = next(sgk.split(df_tr, y, groups))
    df_train = df_tr.iloc[idx_tr].reset_index(drop=True)
    df_val   = df_tr.iloc[idx_va].reset_index(drop=True)

    feat_cols = [c for c in df_tr.columns if c not in ['file','group','rpm','y']]

    X_train = df_train[feat_cols].to_numpy(np.float64)
    y_train = df_train['y'].to_numpy(int)
    X_val   = df_val[feat_cols].to_numpy(np.float64)
    y_val   = df_val['y'].to_numpy(int)
    X_test  = df_te[feat_cols].to_numpy(np.float64)
    y_test  = df_te['y'].to_numpy(int)

    meta = {
        'feat_cols': feat_cols,
        'label_names': cfg.label_names,
        'train_csv': train_csv, 'test_csv': test_csv,
        'df_train': df_train, 'df_val': df_val, 'df_test': df_te
    }
    return X_train, y_train, X_val, y_val, X_test, y_test, meta
