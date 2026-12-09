# Label-Efficient EuroSAT

项目 A 的可复现实验代码：在固定 EuroSAT test set 上，比较低标签场景下的经典 baseline、从头训练 CNN、ImageNet transfer learning 与 Sentinel-2 domain-specific pretraining。

## 实验定义

- 数据：EuroSAT 27,000 张 64x64 Sentinel-2 图像。代码合并 TorchGeo 的三个互斥清单，再按固定 seed 生成 proposal 要求的 stratified 80/10/10 split（21,600 / 2,700 / 2,700）。
- 标签预算：只对 train split 做 1%、5%、10%、100% 分层抽样；validation 和 test 始终固定。
- 指标：accuracy、macro-F1；最佳 run 生成 confusion matrix。
- Baselines：13-band mean/std + Random Forest；RGB Small CNN。
- Main methods：RGB ImageNet ResNet-50、13-band ImageNet ResNet-50、13-band SSL4EO-S12 MoCo ResNet-50；三者统一使用 timm ResNet-50 实现。
- Ablation：将 visible / red-edge / NIR / SWIR 组在标准化后置零，保持网络结构不变。

这里刻意固定了三个容易造成“结果看似正常但比较无效”的细节：TorchGeo 原始清单实际是 60/20/20，不能直接当成 proposal 的 80/10/10；所有 low-label subset 只从重建后的 train split 抽取；13-band 输入严格使用卫星预训练权重的 band order `B01...B08,B8A,B09...B12`。

## Jupyter / 本地快速开始

建议 Python 3.10 或 3.11。数据约 2 GB，模型权重会另行下载。项目本身不需要安装；`requirements.txt` 只列出运行所需的第三方库。当前 Mac 已验证的组合是 Python 3.10、PyTorch 2.10、TorchGeo 0.6.2，并可使用 Apple MPS。

如果想交互式执行，直接打开 [notebooks/eurosat_experiments.ipynb](notebooks/eurosat_experiments.ipynb)。Notebook 包含环境检查、数据准备、单次训练、可选 sweep 和结果可视化；默认不会直接启动完整 sweep，也不会安装项目或创建环境。

```bash
# 下载数据、校验 checksum，并只用 train split 计算 13-band mean/std。
python src/train.py prepare --download

# 最小 smoke run：约 216 个训练样本。
python src/train.py train \
  --model small_cnn --fraction 0.01 --seed 0

# 查看完整 proposal matrix，不启动训练。
python src/train.py sweep --dry-run

# 正式顺序执行；已经完成的 metrics.json 会自动跳过。
python src/train.py sweep

# 汇总 CSV、learning curve 和最佳 confusion matrix。
python src/train.py summarize
```

## 单次实验

```bash
python src/train.py train --model random_forest --fraction 0.01 --seed 0
python src/train.py train --model small_cnn --fraction 0.05 --seed 1
python src/train.py train --model resnet50_imagenet_rgb --fraction 0.01 --seed 0
python src/train.py train --model resnet50_imagenet_13 --fraction 0.01 --seed 0
python src/train.py train --model resnet50_satellite_13 --fraction 0.01 --seed 0
```

每个 run 写到 `outputs/<model>_f<fraction>_s<seed>/`：

- `metrics.json`：运行配置、device、validation history、test accuracy / macro-F1 / confusion matrix
- `best.pt`：按 validation macro-F1 选择的 neural checkpoint
- `model.joblib`：Random Forest model

数据与输出目录可通过命令行的 `--data-root`、`--artifacts-dir`、`--output-dir` 修改。重复 run 默认跳过；确认需要重跑时使用 `--force`。

## Band ablation

先通过主实验确定更好的 13-band 初始化，再运行：

```bash
python src/train.py sweep --band-ablation
```

注意这里测量的是“该组 band 在推理和重新训练时均不可用”的效果。置零发生在 train-set normalization 之后，因此零值等价于该 band 的训练均值。

## 推荐执行顺序

1. `prepare --download`：一次性准备数据和 normalization cache。
2. 先跑 RF 和 1% Small CNN，确认数据链路。
3. 跑三个 1% ResNet、seed 0，确认 GPU memory 与权重下载。
4. 再运行 `python src/train.py sweep`；低标签 ResNet 使用 3 seeds / 30 epochs，full-label 使用 1 seed / 15 epochs 控制成本。
5. 主结果稳定后再跑 band ablation，不要一开始扩大实验矩阵。

## 设计边界

- 这是训练/评估 codebase，不把 2 GB 数据或 checkpoints 提交到 Git。
- Proposal 要求 train-set normalization，所以三个 ResNet 均使用相同的训练集 band statistics；这保证下游比较一致，但不同于直接套用各预训练权重自带 normalization。
- EuroSAT 类别大致均衡，neural loss 不做 class weighting；Random Forest 使用 `class_weight="balanced"` 以增强极低标签时的稳健性。
- 当前 sweep 是顺序执行，适合单张 Colab T4。多 GPU/集群调度应在结果格式稳定后再加。

## 代码结构

```text
src/
  data.py                数据、固定 split、低标签抽样与 augmentation
  models.py              Small CNN 与三种 ResNet-50 初始化
  train.py               RF、神经网络训练、sweep 和结果汇总
notebooks/
  eurosat_experiments.ipynb
```

## 参考接口

- TorchGeo EuroSAT dataset: https://docs.torchgeo.org/en/stable/api/datasets.html#torchgeo.datasets.EuroSAT
- TorchGeo pretrained weights: https://docs.torchgeo.org/en/stable/tutorials/pretrained_weights.html
