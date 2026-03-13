
# -*- coding: utf-8 -*-
"""
mlp.py —— PyTorch 版本
----------------------
- 多层感知机（ReLU + Dropout），交叉熵 + 类别权重
- 早停（监控验证集 macro-F1）
- 保存：models/best_mlp.pt
- 输出：混淆矩阵、分类报告与训练曲线
"""
from __future__ import annotations
import os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score

from config import CFG

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: list, num_classes: int, dropout: float):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(dropout)]
            last = h
        layers += [nn.Linear(last, num_classes)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): 
        return self.net(x)

def train_mlp(X_train, y_train, X_val, y_val, X_test, y_test, feat_names, cfg: CFG):
    os.makedirs(cfg.out_dir, exist_ok=True)
    # 归一化：使用 StandardScaler（按训练集拟合）
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    val_ds   = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
    test_ds  = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    tr_loader = DataLoader(train_ds, batch_size=cfg.mlp_batch, shuffle=True)
    va_loader = DataLoader(val_ds, batch_size=1024)
    te_loader = DataLoader(test_ds, batch_size=1024)

    model = MLP(in_dim=X_train.shape[1], hidden=cfg.mlp_hidden, num_classes=len(cfg.label_names), dropout=cfg.mlp_dropout).to(device)
    # 类别权重
    if cfg.use_class_weight:
        from sklearn.utils.class_weight import compute_class_weight
        w = compute_class_weight(class_weight='balanced', classes=np.arange(len(cfg.label_names)), y=y_train)
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    else:
        weight = None
    crit = nn.CrossEntropyLoss(weight=weight)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg.mlp_lr, weight_decay=cfg.mlp_weight_decay)

    best_f1, best_state = -1, None
    history = {'train_loss':[], 'val_loss':[], 'val_f1':[], 'val_acc':[]}
    patience, bad = cfg.mlp_patience, 0

    for epoch in range(1, cfg.mlp_max_epoch+1):
        model.train()
        tl = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward(); optim.step()
            tl += float(loss.item()) * len(xb)
        tl /= max(1, len(train_ds))

        # 验证
        model.eval()
        with torch.no_grad():
            va_logits = []
            for xb,yb in va_loader:
                xb = xb.to(device)
                va_logits.append(model(xb).cpu().numpy())
            va_logits = np.vstack(va_logits)
            va_pred = va_logits.argmax(1)
            va_loss = float(nn.CrossEntropyLoss()(torch.tensor(va_logits), torch.tensor(y_val, dtype=torch.long)).item())
            va_f1   = f1_score(y_val, va_pred, average='macro', zero_division=0)
            va_acc  = accuracy_score(y_val, va_pred)

        history['train_loss'].append(tl); history['val_loss'].append(va_loss)
        history['val_f1'].append(va_f1); history['val_acc'].append(va_acc)

        if va_f1 > best_f1:
            best_f1 = va_f1; bad = 0
            best_state = model.state_dict()
        else:
            bad += 1
            if bad >= patience:
                break

    # 测试
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = []
        for xb,yb in te_loader:
            xb = xb.to(device)
            logits.append(model(xb).cpu().numpy())
        logits = np.vstack(logits)
        y_pred = logits.argmax(1)

    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(cfg.label_names))))
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5,4), dpi=cfg.fig_dpi)
    plt.imshow(cm, cmap='Blues')
    plt.colorbar(); plt.xticks(range(len(cfg.label_names)), cfg.label_names)
    plt.yticks(range(len(cfg.label_names)), cfg.label_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, int(cm[i,j]), ha='center', va='center', color='black')
    plt.tight_layout()
    cm_path = os.path.join(cfg.out_dir, 'mlp_confusion.png'); plt.savefig(cm_path); plt.close()

    # 报告
    report = classification_report(y_test, y_pred, target_names=cfg.label_names, digits=4, zero_division=0)
    with open(os.path.join(cfg.out_dir, 'mlp_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report+"\n")

    # 训练曲线
    plt.figure(figsize=(6,3), dpi=cfg.fig_dpi)
    plt.plot(history['val_f1'], label='val F1'); plt.plot(history['val_acc'], label='val Acc')
    plt.legend(); plt.tight_layout()
    hp = os.path.join(cfg.out_dir, 'mlp_history.png'); plt.savefig(hp); plt.close()

    # 保存模型
    ckpt = {
        'in_dim': X_train.shape[1],
        'hidden': cfg.mlp_hidden,
        'num_classes': len(cfg.label_names),
        'dropout': cfg.mlp_dropout,
        'state_dict': best_state
    }
    torch.save(ckpt, cfg.best_model_path)

    return {
        'report': report,
        'confusion_path': cm_path,
        'history_plot': hp,
        'best_val_f1': float(best_f1)
    }
