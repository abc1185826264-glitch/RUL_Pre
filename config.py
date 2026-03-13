# -*- coding: utf-8 -*-
"""
配置文件（直接修改本文件的参数）
--------------------------------
- data_root 指向包含 source/ 与 target/ 的目录（若为空，将直接使用已生成的 CSV）
- 统一采样率 fs = 12 kHz
- 窗口长度与重叠在此配置
- 训练/验证/测试划分比例、随机种子等
"""
import os


class CFG:
    # 路径
    data_root = os.path.abspath("./data")
    out_dir = os.path.abspath("./outputs")
    models_dir = os.path.abspath("./models")

    # 采样
    fs_target = 12000  # 统一采样率
    win_sec = 0.2  # 单窗口时长（秒），默认 0.2s -> 2400 点
    overlap = 0.5  # 窗口重叠率
    detrend = True  # 是否去趋势
    standardize_each_window = False  # 是否对每个窗口做零均值/单位方差（建议 False，避免泄漏）

    # 数据划分（按“文件”为组，分层抽样）
    test_size = 0.2
    val_size = 0.2  # 从训练集中再划分验证集的比例
    random_state = 2025

    # 标签（与数据目录一致）
    # 0:N（正常） 1:B（滚动体） 2:IR（内圈） 3:OR（外圈）
    label_names = ['N', 'B', 'IR', 'OR']
    label_map = {'N': 0, 'B': 1, 'IR': 2, 'OR': 3}

    # 特征选择与稳定性（重点：抑制“工况/转速”敏感的特征）
    feature_selection = 'domain_robust'  # ['none','rf','domain_robust']
    select_k = 13  # 用于 MLP/SVM 的特征数（从 26/28 维里选择）
    corr_prune_thr = 0.98  # 先去掉高度相关的特征
    domain_penalty = 2.2  # 域差异惩罚系数 λ（越大越偏好跨工况稳定的特征）

    # 训练：MLP（PyTorch）
    mlp_hidden = [128, 64, 32]
    mlp_dropout = 0.3
    mlp_weight_decay = 5e-4
    mlp_batch = 256
    mlp_lr = 7e-4
    mlp_max_epoch = 1000
    mlp_patience = 40
    use_class_weight = True

    # SVM（对照组）
    svm_c = 10.0
    svm_kernel = 'rbf'
    svm_gamma = 'scale'

    # 输出图像大小
    fig_dpi = 160

    # 路径（自动创建）
    @property
    def best_model_path(self):
        os.makedirs(self.models_dir, exist_ok=True)
        return os.path.join(self.models_dir, "best_mlp.pt")

    @property
    def ensure_dirs(self):
        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(self.models_dir, exist_ok=True)
        return True


CFG = CFG  # 兼容
