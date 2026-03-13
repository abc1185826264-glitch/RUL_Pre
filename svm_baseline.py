
# -*- coding: utf-8 -*-
"""
svm_baseline.py
----------------
- 对照实验：SVM（RBF）+ 标准化
- 输出：混淆矩阵与分类报告
"""
from __future__ import annotations
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from config import CFG

def run_svm(X_train, y_train, X_test, y_test, cfg: CFG):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    clf = SVC(C=cfg.svm_c, kernel=cfg.svm_kernel, gamma=cfg.svm_gamma, class_weight='balanced', probability=False)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(cfg.label_names))))
    plt.figure(figsize=(5,4), dpi=cfg.fig_dpi)
    plt.imshow(cm, cmap='Blues'); plt.colorbar()
    plt.xticks(range(len(cfg.label_names)), cfg.label_names)
    plt.yticks(range(len(cfg.label_names)), cfg.label_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i,j]), ha='center', va='center', color='black')
    plt.tight_layout()
    p = os.path.join(cfg.out_dir, 'svm_confusion.png'); plt.savefig(p); plt.close()

    report = classification_report(y_test, y_pred, target_names=cfg.label_names, digits=4, zero_division=0)
    with open(os.path.join(cfg.out_dir, 'svm_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report+"\n")
    return report
