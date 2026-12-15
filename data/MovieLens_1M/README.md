# 小组实验用 MovieLens-1M（逐用户留一）

在仓库根目录、已配置的 Python 3.10 环境中运行以下命令。

```powershell
python scripts/prepare_ml1m.py
python scripts/prepare_ml1m.py --verify-only
```

第一条命令从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 下载或读取已有的 `../ml-1m.zip`，生成 `data/ML_1M_LOO/` 并校验六个文件。第二条命令可单独核验已有文件，无需重新采样。也可用 `--archive` 指定本地原始压缩包。使用 [预处理脚本](../../scripts/prepare_ml1m.py) 和 [SHA-256 校验清单](../../scripts/ml1m.sha256) 即可复现候选集。

从 `src/` 运行模型时指定 `--path ../data --dataset ML_1M_LOO --regenerate 1`。原版 MovieLens Notebook 的全局时间切分与本次逐用户留一法不同，不能混用。Grocery 使用仓库自带的 `Grocery_and_Gourmet_Food`，保留原始切分和负例。
