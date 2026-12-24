# 实验四：变压器未来 96 小时油温预测

每个样本包含 168 小时、6 个变量的调度计划，目标是预测未来 96 小时油温。模式指令中的 0 表示沿用上一有效模式，且输入不包含历史油温，因此模型需要先完成因果模式解码，再刻画多尺度热惯性。本实验保留四个正式版本：固定权重 GRU/滞后核基线、固定 5 折 OOF 与候选模型框架、双主干残差状态模型、自适应 MSE 元 MLP。

## 目录、数据与环境

```text
lab04-transformer-oil-temperature-forecast/
├── README.md
├── requirements.txt
├── data/
│   ├── 学生包/
│   │   ├── train_x.npy               # (13673, 168, 6)
│   │   ├── train_y.npy               # (13673, 96)
│   │   ├── test_x.npy                # (3389, 168, 6)
│   │   ├── sample_submission.csv
│   │   └── README.txt
│   └── 实验_变压器油温预测作业说明.pptx
├── iterations/
│   ├── result_paths.py               # 共享的平铺结果路径解析器
│   ├── iteration-01-baseline/
│   ├── iteration-02-oof-framework/
│   ├── iteration-03-state-models/
│   └── iteration-04-adaptive-meta-mlp/
└── results/
    ├── iteration-01-baseline/
    ├── iteration-02-oof-framework/
    ├── iteration-03-state-models/
    └── iteration-04-adaptive-meta-mlp/
```

输入、标签和提交样例位于 [data/学生包/](data/学生包/)，字段解释见 [学生包 README](data/学生包/README.txt)，任务说明见 [实验四课件](data/实验_变压器油温预测作业说明.pptx)，运行依赖见 [requirements.txt](requirements.txt)。

归档报告记录的原始环境为 Python 3.10、NumPy 2.2、SciPy、LightGBM 和 PyTorch；强模型训练使用 Apple GPU 的 PyTorch MPS 后端。代码也可通过 `--device cpu` 在 CPU 上运行，但完整训练会明显更慢。固定折分与多数训练脚本使用 `seed=2026`，全量训练内部的第二阶段固定使用 2027/2028，RNG 均显式重置。

随机种子会固定数据划分、初始化和样本顺序；不同 PyTorch/硬件后端之间仍可能有浮点舍入与非确定性算子差异。仓库结果与报告数字来自同一次已归档实际运行；在另一环境重训，末位小数或提交哈希可能略有变化，应保留新运行日志再更新指标。

在实验主目录（仓库根目录下的 `code/lab04-transformer-oil-temperature-forecast`）安装：

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` 包含 NumPy、pandas、PyTorch、SciPy 与 LightGBM。Apple Silicon 以外的机器运行带 `--device` 的脚本时请显式传入 `--device cpu`；无 MPS 时，`make_submission.py` 与 `make_mc_oof.py` 会自动回退到 CPU。

## 结果文件的平铺约定

每次迭代的模型、OOF 预测、指标、日志和提交全部存放在 `results/iteration-.../` 根层，不再建立 `model-artifacts/`、`screening/`、`oof-predictions/` 等子目录。共享模块 [result_paths.py](iterations/result_paths.py) 先查找当前平铺文件名（例如 `state_dual.pt`），再兼容带类别前缀的冲突安全文件名（例如 `model-artifacts__tcn__fold_0.pt`）和旧版嵌套路径；新输出始终写入迭代结果根层。

## 迭代与运行

下面的完整重训命令均从实验主目录执行。仓库已经包含实际运行结果；只验证报告或生成一次 v4 提交时，直接运行“已有结果快速入口”即可。完整训练可能持续数小时。

### Iteration 01 — 固定权重 GRU + 完整滞后核

[第一版脚本](iterations/iteration-01-baseline/oil_temperature_forecast.py)对模式指令做逐样本前向填充，构造 22/32 维因果特征和多尺度 EMA。模型包括 GRU-A、GRU-B、完整滞后核岭回归，并按固定权重 `0.140 / 0.817 / 0.043` 融合。留出验证的融合 MAE 0.6512、RMSE 0.8289；教师端正式 MSE 0.6485。

从零重训第一版：

```bash
python iterations/iteration-01-baseline/oil_temperature_forecast.py
```

输出直接位于 `results/iteration-01-baseline/`：`gru_a.pt`、`gru_b.pt`、`linear_lag.npz` 和 `submission.csv`。指定 `--holdout 2673` 可复现本地留出诊断；默认 0 表示全量训练。

### Iteration 02 — 固定 5 折 OOF 与候选模型框架

[oof_framework.py](iterations/iteration-02-oof-framework/oof_framework.py)围绕同一份随机 5 折切分训练线性滞后核、LightGBM、TCN、残差状态模型和 v1 GRU-B；每折只在该折训练部分拟合标准化参数与模型。`mps_lab.py`、`mps_state_wide.py`、`mps_state_dual.py` 等再用更丰富特征筛选宽 GRU、双主干状态模型。最终五个成员为 v1 GRU-B、宽 GRU、TCN 状态模型、旧残差状态模型和线性核，按完整 OOF 上的 MSE 单纯形权重融合。教师端正式 MSE 从 v1 的 0.6485 降至 v2 的 0.6293。

完整顺序如下；任一步失败时后续步骤不应继续：

```bash
# 1. 固定折分和常规模型 OOF
python iterations/iteration-02-oof-framework/oof_framework.py \
  --models linear_lag,lightgbm,tcn,state_residual,v1_gru_b

# 2. 逐折筛选宽 GRU / TCN，并训练其状态模型
for fold in 0 1 2 3 4; do
  python iterations/iteration-02-oof-framework/mps_lab.py --preset gru_w96 --fold "$fold"
  python iterations/iteration-02-oof-framework/mps_lab.py --preset tcn96 --fold "$fold"
  python iterations/iteration-02-oof-framework/mps_state_wide.py --fold "$fold"
  python iterations/iteration-02-oof-framework/mps_state_residual.py --fold "$fold"
  python iterations/iteration-02-oof-framework/mps_state_dual.py --fold "$fold"
done

# 3. 聚合 OOF、求解 MSE 融合权重并生成候选提交
python iterations/iteration-02-oof-framework/aggregate_mps_oof.py
python iterations/iteration-02-oof-framework/analyze_oof.py
python iterations/iteration-02-oof-framework/train_full_v2.py
```

`oof_framework.py` 保存固定折分 `oof_splits.npz`、逐折预测/指标及 `*_oof.npy`；`analyze_oof.py` 写 `summary.json` 和 `meta_weights_mse.npz`；全量脚本读取 v1 的检查点和本迭代 OOF 权重，写出各成员 `*_test.npy`、`v2_blend_test.npy`、`meta_weights_used.json` 和 `submission_v2_mse.csv`。全部平铺在 `results/iteration-02-oof-framework/`。

### Iteration 03 — 双主干残差状态模型

[train_full_v3.py](iterations/iteration-03-state-models/train_full_v3.py)在全量数据上训练 `state_on_w96` 与 `state_dual`。前者把宽 GRU 上下文送入残差状态递推器；后者拼接宽 GRU 与增强 TCN 的逐时刻上下文，再由共享解码头同时预测基准和残差。严格逐折 MSE 元融合 OOF MSE 为 0.644156，`state_dual` 单模型 OOF MSE 为 0.657513。

第三版先逐折训练两个新状态模型，再聚合、求权重并全量训练；基础宽 GRU/TCN 检查点在缺失时从 v2 结果读取：

```bash
for fold in 0 1 2 3 4; do
  python iterations/iteration-03-state-models/mps_state_wide.py --fold "$fold"
  python iterations/iteration-03-state-models/mps_state_dual.py --fold "$fold"
done
python iterations/iteration-03-state-models/aggregate_mps_oof.py
python iterations/iteration-03-state-models/analyze_oof.py
python iterations/iteration-03-state-models/train_full_v3.py
```

`aggregate_mps_oof.py` 将各折预测聚合成 `*_oof.npy`；`analyze_oof.py` 写 `summary.json`、`meta_weights_mse_v3.npz`；`train_full_v3.py` 写 `state_on_w96.pt`、`state_dual.pt`、对应测试预测、`v3_blend_test.npy`、`meta_weights_v3_used.json` 和 `submission_v3_mse.csv`，都在 `results/iteration-03-state-models/` 根层。

### Iteration 04 — 自适应 MSE 元 MLP

第三版只使用固定线性权重；第四版在基准融合预测上，根据预测步长、有效模式、当前六通道输入和成员间分歧学习一个受限残差修正。外层验证严格沿用同一 5 折，每折的线性权重、标准化统计量和残差尺度都只从另外四折拟合。嵌套 OOF MSE 从 v3 的 0.644156 降至 0.642397。

`make_mc_oof.py` 是 MC Dropout 对照，先运行它（可选）：

```bash
python iterations/iteration-04-adaptive-meta-mlp/make_mc_oof.py
```

复现主模型与最终提交：

```bash
python iterations/iteration-04-adaptive-meta-mlp/meta_mlp.py
python iterations/iteration-04-adaptive-meta-mlp/make_submission.py
```

`meta_mlp.py` 输出 `meta_mlp_oof.npy`、`meta_linear_oof.npy`、`meta_summary.json` 和 `meta_mlp_full.pt`；`make_submission.py` 读取全量元模型及 v2 各成员测试预测，输出 `v4_blend_test.npy` 与 `submission_v4_mse.csv`。全部平铺在 `results/iteration-04-adaptive-meta-mlp/`。

只重建已有 v4 提交（不需要重新训练元 MLP）：

```bash
python iterations/iteration-04-adaptive-meta-mlp/make_submission.py
```

## 评价指标与最终报告

正式评分为 MSE，MSE 越低越好；RMSE、MAE、残差自相关和逐折误差作为诊断指标。v1、v2 有教师端正式 MSE，v3、v4 目前只有本地严格 OOF 结果与候选提交，不能把 OOF MSE 写成教师端正式成绩。所有输入路径以脚本位置解析，所有输出都直接写入对应迭代的结果根目录。

完整版本分析、无效尝试、逐折表与结论见 [实验四报告](../../实验四.docx)。
