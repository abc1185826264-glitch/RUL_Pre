
# -*- coding: utf-8 -*-
"""
rf_select.py
------------
- 使用 RandomForest 对所有特征（默认 28 维）做重要性排序
- 生成：重要性条形图、Spearman 相关热力图
- 生成：Top1/Top2 的“同轴散点”（不同类别同一坐标范围下的 1D 分布）
- 生成：Top1 vs Top2 的二维散点
- 额外：输出“域稳健”打分（MI/Domain-Discrepancy 融合），并返回推荐的前 K 个特征名
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mutual_info_score
from scipy.spatial.distance import cdist

from config import CFG

def _plot_importance(names, importances, out_path, topN=28, dpi=160):
    idx = np.argsort(importances)[::-1][:topN]
    plt.figure(figsize=(6, 6), dpi=dpi)
    plt.barh(range(len(idx)), np.array(importances)[idx][::-1])
    plt.yticks(range(len(idx)), np.array(names)[idx][::-1], fontsize=9)
    plt.xlabel("RF importance")
    plt.tight_layout()
    plt.savefig(out_path); plt.close()

def _plot_corr(df, feat_cols, out_path, dpi=160):
    corr = df[feat_cols].corr(method='spearman').values
    plt.figure(figsize=(7,6), dpi=dpi)
    plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar()
    plt.xticks(range(len(feat_cols)), feat_cols, rotation=90, fontsize=7)
    plt.yticks(range(len(feat_cols)), feat_cols, fontsize=7)
    plt.tight_layout(); plt.savefig(out_path); plt.close()

def _plot_same_axis_1d(df, feat, out_path, label_names, dpi=160):
    plt.figure(figsize=(6,3), dpi=dpi)
    xs, ys = [], []
    for y, name in enumerate(label_names):
        vals = df.loc[df['y']==y, feat].values
        xs.extend(vals.tolist())
        ys.extend([y]*len(vals))
    plt.scatter(xs, ys, s=6, alpha=0.5)
    plt.yticks(range(len(label_names)), label_names)
    plt.xlabel(feat); plt.ylabel("class")
    plt.tight_layout(); plt.savefig(out_path); plt.close()

def _plot_2d(df, f1, f2, out_path, label_names, dpi=160):
    plt.figure(figsize=(5,5), dpi=dpi)
    for y, name in enumerate(label_names):
        d = df.loc[df['y']==y]
        plt.scatter(d[f1], d[f2], s=8, alpha=0.6, label=name)
    plt.xlabel(f1); plt.ylabel(f2); plt.legend()
    plt.tight_layout(); plt.savefig(out_path); plt.close()

def _mmd_per_feature(x: np.ndarray, domains: np.ndarray) -> np.ndarray:
    """每个特征的一维 MMD（多域）：域间均值差的核距离近似"""
    doms = np.unique(domains)
    # 简化：计算所有域两两间的均值差 |μ_i - μ_j|
    mmd = np.zeros(x.shape[1], float)
    for a in doms:
        for b in doms:
            if a >= b: continue
            xa = x[domains==a]; xb = x[domains==b]
            if len(xa)==0 or len(xb)==0: 
                continue
            mmd += np.abs(np.nanmean(xa, axis=0) - np.nanmean(xb, axis=0))
    return mmd / max(1, (len(doms)*(len(doms)-1)//2))

def rank_and_plot(df_train: pd.DataFrame, cfg: CFG):
    feat_cols = [c for c in df_train.columns if c not in ['file','group','rpm','y']]
    X = df_train[feat_cols].to_numpy(float)
    y = df_train['y'].to_numpy(int)
    domains = df_train['rpm'].astype(str).to_numpy()

    # 1) RF 重要性
    rf = RandomForestClassifier(n_estimators=500, random_state=cfg.random_state, class_weight='balanced', n_jobs=-1)
    rf.fit(X, y)
    importances = rf.feature_importances_.tolist()
    # 2) 相关热力图
    corr_path = os.path.join(cfg.out_dir, 'spearman_corr.png')
    _plot_corr(df_train, feat_cols, corr_path, dpi=cfg.fig_dpi)
    # 3) 条形图
    imp_path = os.path.join(cfg.out_dir, 'rf_importance.png')
    _plot_importance(feat_cols, importances, imp_path, topN=len(feat_cols), dpi=cfg.fig_dpi)
    # 4) Top1/Top2 可视化
    order = np.argsort(importances)[::-1]
    top1, top2 = feat_cols[order[0]], feat_cols[order[1]]
    same1 = os.path.join(cfg.out_dir, f'scatter_same_axis_{top1}.png')
    same2 = os.path.join(cfg.out_dir, f'scatter_same_axis_{top2}.png')
    _plot_same_axis_1d(df_train, top1, same1, cfg.label_names, dpi=cfg.fig_dpi)
    _plot_same_axis_1d(df_train, top2, same2, cfg.label_names, dpi=cfg.fig_dpi)
    plot2d = os.path.join(cfg.out_dir, f'scatter_{top1}_vs_{top2}.png')
    _plot_2d(df_train, top1, top2, plot2d, cfg.label_names, dpi=cfg.fig_dpi)

    # 5) 域稳健打分：MI / (1+λ*MMD)
    mi = np.array([mutual_info_score(y, np.digitize(X[:,i], np.histogram_bin_edges(X[:,i], bins='auto'))) 
                   for i in range(X.shape[1])])
    mmd = _mmd_per_feature(X, domains)
    score = mi / (1.0 + cfg.domain_penalty * (mmd / (np.std(X, axis=0)+1e-9)))
    # 剔除高度相关的特征
    corr = np.abs(df_train[feat_cols].corr(method='spearman').values)
    keep = np.ones(len(feat_cols), dtype=bool)
    for i in np.argsort(score)[::-1]:
        if not keep[i]: 
            continue
        for j in range(i+1, len(feat_cols)):
            if keep[j] and corr[i,j] >= cfg.corr_prune_thr:
                keep[j] = False
    rank_idx = np.argsort(score)[::-1]
    rank_idx = [i for i in rank_idx if keep[i]]
    topk = rank_idx[:cfg.select_k]
    selected = [feat_cols[i] for i in topk]

    # 保存排名
    df_rank = pd.DataFrame({
        'feature': feat_cols,
        'rf_importance': importances,
        'mi': mi,
        'mmd': mmd,
        'domain_robust_score': score,
        'selected': [f in selected for f in feat_cols]
    }).sort_values('domain_robust_score', ascending=False)
    df_rank.to_csv(os.path.join(cfg.out_dir, 'feature_ranking.csv'), index=False)

    return {
        'importance_path': imp_path,
        'corr_path': corr_path,
        'same_axis_paths': [same1, same2],
        'scatter2d_path': plot2d,
        'order_all': [feat_cols[i] for i in order],
        'selected': selected
    }
