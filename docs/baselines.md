# MovieLens-1M 数据交接与基线复现

使用小组仓库 [566ffbb](https://github.com/h6z6h/ReChorus-AHNS/commit/566ffbb3d2484231f4a677892233bce5ec1a2220) 的原版 BPRMF、NeuMF、BaseReader 和 BaseRunner。正式实验固定随机种子 2024，按验证集 NDCG@10 选取最佳模型。

## 正式测试结果

| 数据集 | 模型 | 最佳轮 / 总轮数 | HR@5 | NDCG@5 | HR@10 | NDCG@10 | 平均秒/轮 | 中位秒/轮 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MovieLens-1M | BPRMF | 40 / 49 | 0.4988 | 0.3414 | 0.6787 | 0.3997 | 7.92 | 7.4 |
| MovieLens-1M | NeuMF | 28 / 37 | 0.4670 | 0.3151 | 0.6488 | 0.3738 | 26.68 | 19.3 |
| Amazon Grocery | BPRMF | 114 / 123 | 0.3513 | 0.2454 | 0.4566 | 0.2797 | 3.56 | 3.6 |
| Amazon Grocery | NeuMF | 11 / 20 | 0.2791 | 0.1864 | 0.3948 | 0.2239 | 7.26 | 7.3 |

在这次单种子实验中，BPRMF 在两个数据集上的四项指标都高于 NeuMF。两者的测试 NDCG@10 在 MovieLens-1M 上相差 0.0259，在 Grocery 上相差 0.0558。两组 Grocery 结果均由本机独立训练得到。多种子验证尚未开展。

计时采用各轮实际训练秒数，包含首轮及早停前的全部轮次。MovieLens-1M 上 NeuMF 的第 27 轮耗时 145.4 秒，明显高于该组中位数，已保留在均值中。比较模型计算效率时需考虑这次波动。

数据表包含 [8 行验证和测试记录](baseline_results.csv) 与 [229 行逐轮记录](baseline_epochs.csv)。四份最佳权重重新打分后得到的 32 个指标，均与日志保留的四位小数一致。

## 复现步骤

使用 [README](../README.md) 里的 Python 3.10 环境，在仓库根目录执行以下命令。第一条只准备 MovieLens，后两条分别在各自数据集上顺序运行两个模型。

```powershell
python scripts/prepare_ml1m.py
python scripts/run_baselines.py --dataset ML_1M_LOO
python scripts/run_baselines.py --dataset Grocery_and_Gourmet_Food
```

准备数据时会从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 下载原始压缩包并核验 SHA-256。若下载受限，可将官方 `ml-1m.zip` 放在仓库的上一级目录，再运行第一条命令，也可以用 `--archive "D:\数据\ml-1m.zip"` 指定位置。

出现 `Verified` 表示生成的训练集、验证集、测试集、电影元数据和两份 ID 映射均与 B 的 [SHA-256 清单](../scripts/ml1m.sha256) 一致。已有文件只需运行 `python scripts/prepare_ml1m.py --verify-only`。如校验失败，先检查数据源和依赖版本，保留原清单。

**接入 AHNS 时**，从 `src/` 调用 `main.py`，使用 `--path ../data --dataset ML_1M_LOO --regenerate 1`，以及下文的公共参数。Grocery 使用 `--path ../data --dataset Grocery_and_Gourmet_Food`。项目里的 `ML_1M_LOO` 和原 Notebook 的 `ML_1MTOPK` 切分不同，同一张结果表中的所有模型应使用同一数据目录与候选集。

## 数据口径

| 数据集 | 用户 | 物品 | 训练 | 验证 | 测试 | 合计 |
|---|---:|---:|---:|---:|---:|---:|
| MovieLens-1M | 6,034 | 3,125 | 562,308 | 6,034 | 6,034 | 574,376 |
| Amazon Grocery | 14,681 | 8,713 | 121,892 | 14,681 | 14,681 | 151,254 |

- MovieLens-1M 原始记录共 1,000,209 条。沿用仓库 Notebook 的正反馈阈值（评分至少 4 分），反复剔除正反馈数少于 5 的用户或电影，ID 按原编号数值升序从 1 连续映射。电影类别组合和标题编码保存在 `item_meta.csv`。
- 按组内分工手册采用逐用户留一法。按时间升序，时间相同时保留 `ratings.dat` 原行序。最后一条作测试，倒数第二条作验证，其余作训练。全部用户和电影在训练集均有记录。仓库 Notebook 的 Top-K 部分按全局时间跨度的 80% 和 90% 切分，报告中应注明此处的调整。
- 每条验证和测试正例各配 99 部不同电影。从保留电影中排除用户评过分的全部电影（包括低分）后均匀无放回抽取，验证和测试分别使用 NumPy RandomState 种子 1 和 2。候选列表直接写入 `neg_items`。这一规则只用于 MovieLens 评测。训练时保留框架原生随机负采样，仅排除训练正例。
- Grocery 直接读取仓库 `data/Grocery_and_Gourmet_Food/` 的三份 CSV，保留原切分和候选。基线脚本在临时副本上重建 Reader 缓存，运行结束后自动清理副本。

依照 [GroupLens 数据使用条款](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)，MovieLens 数据仅在本地生成，仓库提供复现脚本和校验清单。报告引用 Harper 与 Konstan（2015），[The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872)。

## 运行环境与参数

本次在 Windows CPU 上使用 Python 3.10.20、PyTorch 2.2.2+cpu、NumPy 1.23.5、pandas 1.5.3、SciPy 1.10.1、scikit-learn 1.2.2。

正式训练参数

```text
--emb_size 64 --lr 1e-3 --l2 1e-6 --batch_size 256 --epoch 200 --early_stop 10 --optimizer Adam
--random_seed 2024 --test_all 0 --metric NDCG,HR --topk 5,10 --main_metric NDCG@10 --num_workers 0 --num_neg 1
```

两种基线使用 Adam、BPR 损失、每条训练正例 1 个负例、`num_workers=0`，OMP 和 MKL 各设为 4 线程。NeuMF 使用默认 `layers=[64]`、`dropout=0`。日志、权重和 `metrics.csv` 分次写入 `runs/<数据集>/<时间戳>/`。可用 `--models NeuMF` 单独运行一个模型。

## 汇总正式实验

每个模型都有一份 `.json` 配置（含依赖版本和统一为 LF 后的训练、验证、测试文件 SHA-256）、完整 `.log` 和最佳 `.pt`。保留这些本地文件，汇总时传入本次运行打印的目录。若分开跑了两个模型，把各自的目录都传入，同一组合只传一次。

```powershell
python scripts/collect_baselines.py "runs/ML_1M_LOO/时间戳1" "runs/Grocery_and_Gourmet_Food/时间戳2"
```

汇总脚本检查四组实验的参数、数据、日志、权重文件和指标，并在 `runs/summary/` 生成两张表。

- `baseline_results.csv` 保存最佳权重载入后的验证集和测试集四项指标。实际训练轮数包含提前停止前的所有轮次，最佳轮次读取框架的 `Best Iter(dev)`。训练时间取每轮日志中 loss 后的秒数求算术平均，不含验证和测试。原始计时精度为 0.1 秒。
- `baseline_epochs.csv` 保存逐轮训练损失、训练秒数、验证 HR@10 和 NDCG@10，供绘制收敛曲线。不同机器、不同线程设置的训练耗时需分开说明。

## 一轮验证结果

仅做环境检查时为训练命令追加 `--epochs 1`。下表和 [baseline_smoke.csv](baseline_smoke.csv) 仅用于确认数据读取与训练流程可用，正式对比使用早停选模后的结果。

| 数据集 | 模型 | HR@5 | NDCG@5 | HR@10 | NDCG@10 | 训练秒数 |
|---|---|---:|---:|---:|---:|---:|
| MovieLens-1M | BPRMF | 0.3121 | 0.2086 | 0.4720 | 0.2601 | 8.9 |
| MovieLens-1M | NeuMF | 0.3187 | 0.2125 | 0.4824 | 0.2652 | 15.7 |
| Amazon Grocery | BPRMF | 0.1862 | 0.1128 | 0.2914 | 0.1471 | 4.5 |
| Amazon Grocery | NeuMF | 0.1960 | 0.1278 | 0.3225 | 0.1685 | 6.7 |
