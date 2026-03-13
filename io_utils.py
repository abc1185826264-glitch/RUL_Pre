
# -*- coding: utf-8 -*-
"""
io_utils.py
-----------
- 扫描源域/目标域 .mat 文件
- 解析信号通道（优先 DE/FE/BA_time 等常见变量名）
- 将 48kHz 统一下采样到 12kHz
- 以“文件”为组进行分层划分（避免同一文件的窗口同时出现在 Train/Test）
- 窗口化并调用 features.extract_features_batch 提取 28 维特征；写入 CSV
"""
from __future__ import annotations
import os, re, glob, math, random
from typing import Dict, Tuple, List
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import resample_poly
from tqdm import tqdm
from config import CFG
from features import extract_features_batch, ALL_FEATURES

def _find_signal_key(mat: Dict) -> str:
    # 常见键
    keys = list(mat.keys())
    for k in ['DE_time','FE_time','BA_time','DE','FE','BA','X','x','acc','signal']:
        if k in mat:
            return k
    # fallback: 第一个 ndarray
    for k in keys:
        if hasattr(mat[k], 'ndim'):
            return k
    raise KeyError("未找到可用的信号键")

def _infer_fs_from_path(path: str, default: int=12000) -> int:
    if '48k' in path or '48K' in path:
        return 48000
    if '12k' in path or '12K' in path:
        return 12000
    return default

def _parse_rpm_from_name(name: str) -> str:
    m = re.search(r'(\d+)\s*rpm', name, flags=re.I)
    if m:
        return m.group(1)
    # 兼容 CWRU：B028_0_(1797rpm).mat 这类；若没有 rpm，返回 'na'
    return 'na'

def _label_from_path(path: str) -> str:
    # 根据目录名推断 B/IR/OR/N
    s = path.replace('\\','/').lower()
    if 'normal' in s:
        return 'N'
    if '/b/' in s or os.sep+'b'+os.sep in s:
        return 'B'
    if '/ir/' in s or os.sep+'ir'+os.sep in s:
        return 'IR'
    if '/or/' in s or os.sep+'or'+os.sep in s:
        return 'OR'
    # 若找不到，继续依据文件名前缀
    base = os.path.basename(path).lower()
    if base.startswith('n'):
        return 'N'
    if base.startswith('b'):
        return 'B'
    if base.startswith('ir'):
        return 'IR'
    if base.startswith('or'):
        return 'OR'
    return 'N'

def _read_one_mat(path: str, fs_target: int) -> Tuple[np.ndarray, int, str]:
    mat = loadmat(path)
    key = _find_signal_key(mat)
    x = np.ravel(mat[key]).astype(float)
    fs_src = _infer_fs_from_path(path, default=fs_target)
    if fs_src != fs_target:
        # 多项式重采样，抗混叠
        x = resample_poly(x, fs_target, fs_src)
    rpm = _parse_rpm_from_name(path)
    return x, fs_target, rpm

def _windowing(x: np.ndarray, fs: int, win_sec: float, overlap: float) -> np.ndarray:
    win = int(round(win_sec * fs))
    hop = max(1, int(round(win * (1-overlap))))
    if win <= 0 or len(x) < win:
        return np.empty((0,0))
    xs = []
    for st in range(0, len(x)-win+1, hop):
        xs.append(x[st:st+win].copy())
    return np.array(xs, dtype=float)

def build_features_and_split(cfg: CFG) -> Tuple[str, str]:
    """
    返回：train_csv, test_csv
    """
    os.makedirs(cfg.out_dir, exist_ok=True)
    # 如果已有 CSV，直接使用
    train_csv = os.path.join(cfg.out_dir, 'features_train.csv')
    test_csv  = os.path.join(cfg.out_dir, 'features_test.csv')
    full_csv  = os.path.join(cfg.out_dir, 'features_full.csv')
    if os.path.exists(train_csv) and os.path.exists(test_csv):
        return train_csv, test_csv

    # 扫描 source
    src = os.path.join(cfg.data_root, 'source')
    if not os.path.isdir(src):
        raise FileNotFoundError("未找到 data/source。请在 config.py 设置正确的 data_root。")

    files = sorted(glob.glob(os.path.join(src, '**', '*.mat'), recursive=True))
    if len(files) == 0:
        raise FileNotFoundError(f"在 {src} 下未找到 .mat 文件")

    # --- 开始修改：恢复旧代码的两阶段逻辑 ---

    # 阶段 1：收集所有窗口和元数据
    print(f"  > [阶段 1/2] 正在扫描 {len(files)} 个 .mat 文件并进行窗口化...")
    all_windows_list = []
    all_metadata_rows = []

    for f in tqdm(files, desc='扫描并窗口化', unit='file'):
        label_str = _label_from_path(f)
        y = cfg.label_map[label_str]
        try:
            x, fs, rpm = _read_one_mat(f, cfg.fs_target)
        except Exception as e:
            print(f"读取失败: {f}, {e}")
            continue

        Xw = _windowing(x, fs, cfg.win_sec, cfg.overlap)
        if Xw.size == 0:
            continue

        all_windows_list.append(Xw)

        # 为该文件的所有窗口准备元数据
        for _ in range(len(Xw)):
            all_metadata_rows.append({
                'file': os.path.relpath(f, start=cfg.data_root),
                'group': os.path.basename(f),
                'rpm': rpm,
                'y': y,
            })

    if not all_windows_list:
        raise RuntimeError("未能从任何文件中提取有效窗口。")

    # 将所有窗口合并为一个大的 Numpy 数组
    X_all = np.vstack(all_windows_list)
    print(f"  > 窗口化完成，共 {len(X_all)} 个窗口。")

    # 阶段 2：对所有窗口并行提取特征（现在会调用我们修复后的并行函数）
    print(f"  > [阶段 2/2] 正在对所有窗口进行特征提取...")
    all_feats = extract_features_batch(X_all, cfg.fs_target)

    # 组合特征和元数据
    df_feats = pd.DataFrame(all_feats, columns=ALL_FEATURES)
    df_meta = pd.DataFrame(all_metadata_rows)
    df_full = pd.concat([df_meta, df_feats], axis=1)

    if len(df_full) == 0:
        raise RuntimeError("未能构建任何样本，请检查数据路径与格式")
    df_full.to_csv(full_csv, index=False)

    # --- 修改结束 ---

    # 分层 + 分组拆分 (这部分逻辑不变)
    tr_mask, te_mask = _group_stratified_split(df_full['y'].astype(int).values, df_full['group'].astype(str).values,
                                               test_size=cfg.test_size, random_state=cfg.random_state)
    df_train = df_full.loc[tr_mask].reset_index(drop=True)
    df_test = df_full.loc[te_mask].reset_index(drop=True)
    df_train.to_csv(train_csv, index=False)
    df_test.to_csv(test_csv, index=False)
    return train_csv, test_csv

def _group_stratified_split(labels: List[int], groups: List[str], test_size: float=0.2, random_state: int=2025):
    """
    简易“分层 + 分组”拆分：
    - 以 group 为基本单位（一个文件的全部窗口始终同属 Train 或 Test）
    - 在 group 层面保证“近似分层”（每个类别在 Test 中都有样本）
    """
    rng = np.random.default_rng(random_state)
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    # 对每个 group 统计主类别
    g_main, g_counts = [], []
    for g in uniq:
        ys = labels[groups==g]
        vals, cnts = np.unique(ys, return_counts=True)
        main = int(vals[np.argmax(cnts)])
        g_main.append(main)
        g_counts.append(cnts.sum())
    g_main = np.array(g_main)
    # 按类别分桶后再随机抽取 test 组
    test_groups = set()
    for c in np.unique(labels):
        idx = np.where(g_main==c)[0]
        n_c = len(idx)
        n_te = max(1, int(round(n_c*test_size)))
        pick = rng.choice(idx, size=n_te, replace=False)
        for p in pick: test_groups.add(uniq[p])
    is_test = np.array([g in test_groups for g in groups])
    return ~is_test, is_test
