# M0/M4 复用检查点评估

在 Windows 11 已训练的 AnomalyDetection 仓库根目录使用原训练环境运行。严格纯评估命令如下。

```powershell
.\run_m0_m4_retrain.bat --eval-only
```

默认复用模式会训练缺失组。加 `--eval-only` 后会在写报表前检查全部请求的 best.ckpt，缺失即报告路径。原始脚本使用 `experiments_results/m0_m4_reviewer_eval`，此 Downloads 副本使用 `experiment_results/m0_m4_reviewer_eval`。自动模式选择请求组中检查点最多的目录，数量相同优先前者。可显式指定 `--output-dir`。检查点与损失曲线按只读方式加载，两份指标 CSV 与 log.md 在所选目录刷新。按原训练设置指定窗口、最大轮数及自定义 SWaT 缓存。本地复制的 Windows 训练日志记录 L=50、最多 50 轮。

```powershell
.\run_m0_m4_retrain.bat --eval-only --epochs 50
```

默认 `val_calibrated` 在带标签验证前缀上最大化 `unadj_f1`。两模型使用相同的阈值候选，包含验证分数 P50～P99.9 和训练分数 P90～P99.9。M4 同时选择 k。阈值和 k 冻结后在互斥后缀上计算各指标。无验证前缀时按训练分数拟合 SPOT，q=0.001，短序列极端外推或拟合失败时使用训练分位数。可传 `--k-select-metric pa50_f1` 或 `pa_f1`。旧协议可通过 `--threshold-mode pot_train_only --k-select-metric pa_f1` 复现。MBA、NAB 的源级重叠标记继续保留。

Windows 入口会在 Python 失败时显示原始异常，并打印保存在 %TEMP% 下的错误日志路径。`--self-check --device cpu` 可检查环境、校准与权重恢复。Linux/macOS 可使用 `./run_m0_m4_retrain.sh --eval-only`。两个入口顶部可设置 EVAL_ONLY、REUSE_CKPT、THRESHOLD_MODE、K_SELECT_METRIC、UNIVAR_QUANTILE，以及原有训练参数。
