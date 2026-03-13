# -*- coding: utf-8 -*-
"""
start.py —— 主入口
------------------
1) 构建/读取特征 CSV（分层+分组）
2) RF 排序 + 相关性热力图 + 可视化 + “域稳健”评分
3) [重要] 将选择的特征列表保存到 selected_features.json
4) 依据 cfg.feature_selection 选择前 K 特征，分别跑 SVM（对照）与 MLP（主模型）
"""
from __future__ import annotations
import os
import json  # 确保导入 json 模块
import numpy as np
import pandas as pd
from config import CFG
from preprocess import load_data
from rf_select import rank_and_plot
from mlp import train_mlp
from svm_baseline import run_svm

def main():
    cfg = CFG()
    cfg.ensure_dirs

    # 1) 加载 & 划分
    print("步骤 1/4: 加载并划分数据...")
    X_train, y_train, X_val, y_val, X_test, y_test, meta = load_data(cfg)
    df_train = meta['df_train']
    print("  > 数据加载完成。")

    # 2) RF 排序 + 域稳健选择
    print("\n步骤 2/4: 执行特征排序与选择...")
    sel = rank_and_plot(df_train, cfg)
    selected = sel['selected']
    if cfg.feature_selection == 'rf':
        order = sel['order_all']
        selected = order[:cfg.select_k]
    elif cfg.feature_selection == 'none':
        selected = meta['feat_cols']
    print(f"  > 特征选择完成，共选定 {len(selected)} 个特征。")

    # --- [ 新增/强化代码开始 ] ---
    # 3) 保存被选中的特征名称到 selected_features.json 文件
    # 这个文件对于后续的任务3&4至关重要
    print(f"\n步骤 3/4: 保存选定特征列表...")
    selected_features_path = os.path.join(cfg.models_dir, 'selected_features.json')
    try:
        with open(selected_features_path, 'w', encoding='utf-8') as f:
            json.dump({'selected': selected}, f, ensure_ascii=False, indent=2)
        print(f"  > 已成功将特征列表保存到: {selected_features_path}")
    except Exception as e:
        print(f"  > [错误] 保存特征列表失败: {e}")
    # --- [ 新增/强化代码结束 ] ---

    # 4) 根据选择的特征子集训练
    print("\n步骤 4/4: 使用选定特征训练并评估模型...")
    feat_cols = meta['feat_cols']
    idx = [feat_cols.index(k) for k in selected]
    X_train_s = X_train[:, idx]
    X_val_s = X_val[:, idx]
    X_test_s = X_test[:, idx]

    # SVM 对照
    print("  > 正在训练 SVM 对照模型...")
    svm_report = run_svm(np.vstack([X_train_s, X_val_s]), np.hstack([y_train, y_val]), X_test_s, y_test, cfg)
    print("  > SVM 训练完成。")

    # MLP 主模型
    print("  > 正在训练 MLP 主模型...")
    res = train_mlp(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, selected, cfg)
    print("  > MLP 训练完成。")

    # 汇总
    summary = {
        'feature_selection': cfg.feature_selection,
        'selected_k': len(selected),
        'selected_features_path': selected_features_path,
        'selected': selected,
        'best_val_f1': res['best_val_f1'],
        'mlp_report_path': os.path.join(cfg.out_dir, 'mlp_report.txt'),
        'svm_report_path': os.path.join(cfg.out_dir, 'svm_report.txt'),
        'mlp_confusion': res['confusion_path'],
        'svm_confusion': os.path.join(cfg.out_dir, 'svm_confusion.png'),
    }
    with open(os.path.join(cfg.out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n✅ 全部完成。主要输出位于:", cfg.out_dir)

if __name__ == '__main__':
    main()