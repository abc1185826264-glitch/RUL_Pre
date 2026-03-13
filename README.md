
# 源域任务（任务1 & 任务2）重构说明

> **不改动文件名**：`config.py / features.py / io_utils.py / preprocess.py / rf_select.py / mlp_controls.py / mlp.py / svm_baseline.py / start.py / README.md`  
> **特征集合**：10 时域 + 10 频域（Welch 相对化）+ 6 熵（SE/FE/PE/DE/BDE/MBDE）= **26 维**  
> **关键改动**：
> - 频域改用 **Welch PSD** + 频率/能量“**相对化**” → 降低转速/工况敏感性  
> - 新增 **域稳健（Domain-Robust）特征选择**：`score = MI / (1 + λ·MMD)`，并去除高度相关（默认 0.98）  
> - 训练阶段统一 **标准化 + 类权重 + Dropout + L2**，早停监控宏 F1  
> - RF 重要性、相关热力图、Top1/Top2 1D 同轴散点与 2D 散点全部保留/更新

## 如何运行
```bash
python start.py
```

- 在 `config.py` 中设置 `data_root` 指向包含 `source/` (`12kHz_*.mat`, `48kHz_*.mat`) 的目录。
- 输出位于 `./outputs/`；最佳 MLP 权重保存到 `./models/best_mlp.pt`。

## 设计要点与原因
1. **为何不用单次 rFFT？**  
   单窗 FFT 方差大、对窗口阶段性非平稳敏感。Welch 能显著抑制方差，实测在跨转速划分时更稳定。
2. **为何加入域稳健选择？**  
   你遇到的“加入很多特征后源域准确率反降”通常是**引入了对工况敏感、与标签弱相关**的特征。  
   我们用 `score = MI / (1 + λ·MMD)` 同时要求“对标签有信息量”（互信息 MI 高）且“跨域差异小”（MMD 低），默认选前 `K=14` 维喂给分类器。λ 可在 `config.py` 中调整。
3. **为何相对化频域指标？**  
   `MeanFreq / Nyquist`、`能量比例` 相比绝对频率（Hz）更稳定，可减少转速改变带来的系统性漂移。  
4. **MBDE 参数**  
   采用 `m=2, ε=10, τ=1..20` 的均值，符合文献建议，具备一致性、鲁棒性和高效性（详见附件论文 3–5 页）。
5. **仍然可以只用 RMS+Kurtosis+DE+SVM**  
   如果你想复现最初 99% 的效果，在 `config.py` 里把 `feature_selection='none'`，并把 `select_k` 改为 3，同时在 `start.py` 里手动指定这三维即可。  
   但为了后续**迁移/跨工况**，建议保留现在的域稳健流程。

## 产物
- `outputs/feature_ranking.csv`：RF 重要性、MI、MMD 与域稳健分数
- `outputs/rf_importance.png` / `outputs/spearman_corr.png`
- `outputs/scatter_same_axis_*.png`、`outputs/scatter_*_vs_*.png`
- `outputs/svm_report.txt`、`outputs/mlp_report.txt`、`outputs/*confusion.png`
- `outputs/selected_features.json`：提交论文/报告时可直接引用

---
**提示**：若后续要做无监督迁移（目标域无标签），你可以在保持本结构的前提下新增 `tca.py` 或 `coral.py`，对选出的特征做对齐，再喂给同一个 MLP。  
