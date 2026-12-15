# 机器学习大作业｜基于 ReChorus 复现 AHNS

本项目基于清华大学开源推荐算法框架 [ReChorus](https://github.com/THUwangcy/ReChorus)（上游提交 `c164ec4303cc20ddcfbd1b57de366a481811d1e5`）搭建，用于复现论文 *Adaptive Hardness Negative Sampling for Collaborative Filtering*（AAAI 2024，官方参考实现：[Riwei-HEU/AHNS](https://github.com/Riwei-HEU/AHNS)）。下方保留 ReChorus 原版说明与 MIT 许可证。

> 小组实验使用 MovieLens-1M 逐用户留一法（`ML_1M_LOO`）和仓库自带的 Amazon Grocery（`Grocery_and_Gourmet_Food`）。参见 [MovieLens 生成与校验](data/MovieLens_1M/README.md) 和 [BPRMF、NeuMF 复现说明](docs/baselines.md)。

已完成随机种子 2024 的四组基线实验。查看[正式验证集和测试集指标](docs/baseline_results.csv)与[逐轮训练记录](docs/baseline_epochs.csv)。AHNS 复现实现位于 `src/models/general/AHNS.py` 与 `src/helpers/AHNSRunner.py`。

## 1. 已验证的环境配置（Windows / Miniforge / CPU）

已实测通过的版本：Python `3.10.22`、`torch==2.2.2+cpu`、`numpy==1.23.5`、`pandas==1.5.3`、`scipy==1.10.1`、`scikit-learn==1.2.2`。

在项目仓库根目录的上一级（或仓库根目录内，按需修改 `$EnvDir` 与 `$CondaExe`）执行以下 PowerShell 命令创建独立环境，不修改系统或用户 `PATH`：

```powershell
# 在本仓库根目录下执行，按本机实际路径修改 $CondaExe 与 $EnvDir
$CondaExe = 'conda'                  # 若未加入 PATH，请填 conda.exe 绝对路径（如 D:\miniforge3\Scripts\conda.exe）
$EnvDir   = '..\.env-rechorus'       # 建议放在仓库外侧，避免误提交

& $CondaExe create --prefix $EnvDir python=3.10 pip -y
& $CondaExe run --prefix $EnvDir python -m pip install "torch==2.2.2" --index-url https://download.pytorch.org/whl/cpu
& $CondaExe run --prefix $EnvDir python -m pip install "numpy==1.23.5" "pandas==1.5.3" "scipy==1.10.1" "scikit-learn==1.2.2" tqdm PyYAML ipython
```

## 2. 复现 BPRMF 和 NeuMF

在仓库根目录激活上方配置的 Python 环境。MovieLens-1M 首次运行时从 GroupLens 下载，已有 `../ml-1m.zip` 时直接读取。脚本自动核对 [SHA-256 清单](scripts/ml1m.sha256)。Amazon Grocery 沿用仓库原始文件。

```powershell
python scripts/prepare_ml1m.py
python scripts/run_baselines.py --dataset ML_1M_LOO
python scripts/run_baselines.py --dataset Grocery_and_Gourmet_Food
```

每条基线命令默认依次训练两个模型，最多 200 轮。仅测试流程时追加 `--epochs 1`，只运行指定模型时追加 `--models NeuMF` 或 `--models BPRMF`。参数、日志、最佳权重和指标写入 `runs/<数据集>/<时间戳>/`。

<details>
<summary>原版 BPRMF 在 Grocery 上的单轮环境检查命令</summary>

以下命令在仓库根目录执行，使用框架自带的 `data/Grocery_and_Gourmet_Food` 数据，并将缓存、权重与日志统一写入仓库外侧临时目录 `..\.tmp-ahns`（验证结束后直接删除该临时目录即可保持仓库干净）：

```powershell
$CondaExe = 'conda'                  # 或填 conda.exe 绝对路径
$EnvDir   = (Resolve-Path '..\.env-rechorus').Path
$TempRoot = Join-Path (Resolve-Path '..').Path '.tmp-ahns'
$Dataset  = 'Grocery_and_Gourmet_Food'
$DataRoot = Join-Path $TempRoot 'data'
$DataCopy = Join-Path $DataRoot $Dataset

New-Item -ItemType Directory -Path $DataCopy -Force | Out-Null
foreach ($File in 'train.csv', 'dev.csv', 'test.csv') {
    Copy-Item -LiteralPath (Join-Path 'data' "$Dataset\$File") -Destination $DataCopy -ErrorAction Stop
}

$SmokeArgs = @(
    '--model_name', 'BPRMF', '--dataset', $Dataset, '--path', $DataRoot
    '--epoch', '1', '--batch_size', '256', '--num_workers', '0'
    '--random_seed', '2024', '--num_neg', '1', '--test_all', '0'
    '--metric', 'NDCG,HR', '--topk', '5,10', '--main_metric', 'NDCG@10'
    '--save_final_results', '0', '--regenerate', '1'
    '--log_file', (Join-Path $TempRoot 'smoke.log')
    '--model_path', (Join-Path $TempRoot 'smoke.pt')
)

Push-Location -LiteralPath 'src'
try {
    & $CondaExe run --prefix $EnvDir --no-capture-output python -B main.py @SmokeArgs
} finally {
    Pop-Location
}
```

验收完成后清理临时目录：

```powershell
Remove-Item -LiteralPath $TempRoot -Recurse -Force
```

</details>

## 3. 运行 AHNS

[AHNS.py](src/models/general/AHNS.py) 继承 BPRMF，使用训练集生成候选池。框架恢复候选得分的原始顺序后，模型在 `loss()` 内选出一个负例并计算 BPR 损失。[AHNSRunner.py](src/helpers/AHNSRunner.py) 继承 BaseRunner，在每轮验证完成后记录整轮统计。两份文件都要保留。

在仓库根目录打开 PowerShell。命令使用已配置好的独立环境，在仓库外新建一次运行的目录。重复运行时更换目录名；跑 MovieLens 时先执行第 2 节 `prepare_ml1m.py` 并改传 `--dataset ML_1M_LOO`。

```powershell
$Python = (Resolve-Path '..\.env-rechorus\python.exe').Path
$Run = Join-Path (Resolve-Path '..').Path 'experiments\grocery-ahns-p2-check'
if (Test-Path -LiteralPath $Run) { throw '请更换运行目录，避免覆盖已有结果' }
New-Item -ItemType Directory -Path $Run -ErrorAction Stop | Out-Null
$Settings = @(
    '--model_name', 'AHNS', '--path', 'data', '--dataset', 'Grocery_and_Gourmet_Food'
    '--emb_size', '64', '--lr', '1e-3', '--l2', '1e-6', '--batch_size', '256'
    '--candidate_size', '16', '--alpha', '0.1', '--beta', '0.5', '--p', '-2'
    '--ahns_base', 'clamp', '--epoch', '2', '--num_workers', '0', '--random_seed', '2024'
    '--test_all', '0', '--metric', 'NDCG,HR', '--topk', '5,10', '--main_metric', 'NDCG@10'
    '--save_final_results', '0', '--regenerate', '1'
    '--log_file', (Join-Path $Run 'run.log'), '--model_path', (Join-Path $Run 'best.pt')
    '--ahns_csv', (Join-Path $Run 'epochs.csv')
)
& $Python -B src/main.py @Settings
if ($LASTEXITCODE -ne 0) { throw '训练失败，请查看终端报错和 run.log' }
```

- `run.log` 保存训练和最佳模型复评信息，`best.pt` 保存验证集选出的权重。框架会在数据目录重建本机的 `BaseReader.pkl` 缓存。
- `epochs.csv` 每个完成验证的训练轮次一行，包含按样本平均的损失、耗时、选中负例硬度和验证指标。缺省路径由日志文件名派生，例如 `run.epochs.csv`。训练时拒绝覆盖已有 CSV。
- 默认 `--ahns_base clamp` 对求幂底数设置下限，`raw` 用于对照作者的直接求幂。两种模式都在得分或目标非有限时停止。硬度取正例得分高于 `--ahns_eps` 的样本上，逐例计算负例得分与正例得分的比值再求平均。无有效样本时结果留空。请同时查看 `hardness_coverage` 和 `clamp_rate`。

## 4. 正式实验公共参数

所有模型使用相同的切分和评测候选，根据验证集 NDCG@10 选择最佳权重。BPRMF 和 NeuMF 均使用 `--num_neg 1`（NeuMF 其余参数保持框架默认值），AHNS 由 `--candidate_size` 控制训练候选池大小。

```text
--emb_size 64 --lr 1e-3 --l2 1e-6 --batch_size 256 --epoch 200 --early_stop 10 --optimizer Adam
--random_seed 2024 --test_all 0 --metric NDCG,HR --topk 5,10 --main_metric NDCG@10 --num_workers 0
```

---

![logo](./docs/_static/logo2.0.png)
---

![PyPI - Python Version](https://img.shields.io/badge/pyhton-3.10-blue) 
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
![GitHub repo size](https://img.shields.io/github/repo-size/THUwangcy/ReChorus) 
[![arXiv](https://img.shields.io/badge/arXiv-ReChorus-%23B21B1B)](https://arxiv.org/abs/2405.18058)


ReChorus2.0 is a modular and task-flexible PyTorch library for recommendation, especially for research purpose. It aims to provide researchers a flexible framework to implement various recommendation tasks, compare different algorithms, and adapt to diverse and highly-customized data inputs. We hope ReChorus2.0 can serve as a more convinient and user-friendly tool for researchers, so as to form a "Chorus" of recommendation tasks and algorithms.

The previous version of ReChorus can be found at [ReChorus1.0](https://github.com/THUwangcy/ReChorus/tree/ReChorus1.0)

## What's New in ReChorus2.0:

- **New Tasks**: Newly supporting the context-aware top-k recommendation and CTR prediction task. Newly supporting the Impression-based re-ranking task.
- **New Models**: Adding Context-aware Recommenders and Impression-based Re-ranking Models. Listed below.
- **New dataset format**: Supporting various contextual feature input. Customizing candidate item lists in training and evaluation. Supporting variable length positive and negative samples.
- **Task Flexible**: Each model can serve for different tasks, and task switching is conveniently achieved by altering *model mode*.
  

This framework is especially suitable for researchers to choose or implement desired experimental settings, and compare algorithms under the same setting. The characteristics of our framework can be summarized as follows:

- **Modular**: primary functions modularized into distinct components: runner, model, and reader, facilitating code comprehension and integration of new features.
  
- **Swift**: concentrate on your model design ***in a single file*** and implement new models quickly.

- **Efficient**: multi-thread batch preparation, special implementations for the evaluation, and around 90% GPU utilization during training for deep models.

- **Flexible**: implement new readers or runners for different datasets and experimental settings, and each model can be assigned with specific helpers.

## Structure

Generally, ReChorus decomposes the whole process into three modules:

- [Reader](https://github.com/THUwangcy/ReChorus/tree/master/src/helpers/BaseReader.py): read dataset into DataFrame and append necessary information to each instance
- [Runner](https://github.com/THUwangcy/ReChorus/tree/master/src/helpers/BaseRunner.py): control the training process and model evaluation, including evaluation metrics.
- [Model](https://github.com/THUwangcy/ReChorus/tree/master/src/models/BaseModel.py): define how to generate output (predicted labels or ranking scores) and prepare batches.

![logo](./docs/_static/module_new.png)

## Requirements & Getting Started
See in the doc for [Requirements & Getting Started](https://github.com/THUwangcy/ReChorus/tree/master/docs/Getting_Started.md).

## Tasks & Settings

The tasks & settings are listed below

<table>
<tr><th> Tasks </th><th> Runner </th><th> Metrics </th><th> Loss Functions</th><th> Reader </th><th> BaseModel </th><th> Models</th><th> Model Modes </th></tr>
<tr><td rowspan="3"> Top-k Recommendation </td><td rowspan="3"> BaseRunner </td><td rowspan="3"> HitRate NDCG </td><td rowspan="3"> BPR </td><td> BaseReader </td><td> BaseModel.GeneralModel </td><td> general </td><td> '' </td></tr>
<tr><td> SeqReader </td><td> BaseModel.SequentialModel </td><td> sequential </td><td> '' </td></tr>
<tr><td> ContextReader </td><td> BaseContextModel.ContextModel </td><td> context </td><td> 'TopK' </td></tr>
<tr><td> CTR Prediction </td><td> CTRRunner </td><td> AUC Logloss </td><td> BPR, BCE </td><td> ContextReader </td><td> BaseContextModel.ContextCTRModel </td><td> context </td><td> 'CTR' </td></tr>
<tr><td rowspan="4"> Impression-based Ranking </td><td rowspan="4"> ImpressionRunner </td><td rowspan="4"> HitRate NDCG MAP </td><td rowspan="4"> List-level BPR, Listnet loss, Softmax cross entropy loss, Attention rank </td><td> ImpressionReader </td><td> BaseImpressionModel.ImpressionModel </td><td> general </td><td> 'Impression' </td></tr>
<tr><td> ImpressionSeqReader </td><td> BaseImpressionModel.ImpressionSeqModel </td><td> sequential </td><td> 'Impression' </td></tr>
<tr><td> ImpressionReader </td><td> BaseRerankerModel.RerankModel </td><td> reranker </td><td> 'General' </td></tr>
<tr><td> ImpressionSeqReader </td><td> BaseRerankerModel.RerankSeqModel </td><td> reranker </td><td> 'Sequential' </td></tr>
</table>


## Arguments
See in the doc for [Main Arguments](https://github.com/THUwangcy/ReChorus/tree/master/docs/Main_Arguments.md).

## Models
See in the doc for [Supported Models](https://github.com/THUwangcy/ReChorus/tree/master/docs/Supported_Models.md).

Experimental results and corresponding configurations are shown in [Demo Script Results](https://github.com/THUwangcy/ReChorus/tree/master/docs/demo_scripts_results/README.md).


## Citation

**If you find ReChorus is helpful to your research, please cite either of the following papers. Thanks!**

```
@inproceedings{li2024rechorus2,
  title={ReChorus2. 0: A Modular and Task-Flexible Recommendation Library},
  author={Li, Jiayu and Li, Hanyu and He, Zhiyu and Ma, Weizhi and Sun, Peijie and Zhang, Min and Ma, Shaoping},
  booktitle={Proceedings of the 18th ACM Conference on Recommender Systems},
  pages={454--464},
  year={2024}
}
```
```
@inproceedings{wang2020make,
  title={Make it a chorus: knowledge-and time-aware item modeling for sequential recommendation},
  author={Wang, Chenyang and Zhang, Min and Ma, Weizhi and Liu, Yiqun and Ma, Shaoping},
  booktitle={Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval},
  pages={109--118},
  year={2020}
}
```
```
@article{王晨阳2021rechorus,
  title={ReChorus: 一个综合, 高效, 易扩展的轻量级推荐算法框架},
  author={王晨阳 and 任一 and 马为之 and 张敏 and 刘奕群 and 马少平},
  journal={软件学报},
  volume={33},
  number={4},
  pages={0--0},
  year={2021}
}
```

This is also our public implementation for the following papers (codes and datasets to reproduce the results can be found at corresponding branch):


- *Chenyang Wang, Min Zhang, Weizhi Ma, Yiqun Liu, and Shaoping Ma. [Make It a Chorus: Knowledge- and Time-aware Item Modeling for Sequential Recommendation](http://www.thuir.cn/group/~mzhang/publications/SIGIR2020Wangcy.pdf). In SIGIR'20.*

```bash
git clone -b SIGIR20 https://github.com/THUwangcy/ReChorus.git
```

- *Chenyang Wang, Weizhi Ma, Min Zhang, Chong Chen, Yiqun Liu, and Shaoping Ma. [Towards Dynamic User Intention: Temporal Evolutionary Effects of Item Relations in Sequential Recommendation](https://chenchongthu.github.io/files/TOIS-KDA-wcy.pdf). In TOIS'21.*

```bash
git clone -b TOIS21 https://github.com/THUwangcy/ReChorus.git
```

- *Chenyang Wang, Weizhi Ma, Chong, Chen, Min Zhang, Yiqun Liu, and Shaoping Ma. [Sequential Recommendation with Multiple Contrast Signals](https://dl.acm.org/doi/pdf/10.1145/3522673). In TOIS'22.*

```bash
git clone -b TOIS22 https://github.com/THUwangcy/ReChorus.git
```

- *Chenyang Wang, Zhefan Wang, Yankai Liu, Yang Ge, Weizhi Ma, Min Zhang, Yiqun Liu, Junlan Feng, Chao Deng, and Shaoping Ma. [Target Interest Distillation for Multi-Interest Recommendation](). In CIKM'22.*

```bash
git clone -b CIKM22 https://github.com/THUwangcy/ReChorus.git
```

## Contact

**ReChorus 1.0**: Chenyang Wang (THUwangcy@gmail.com)

**ReChorus 2.0**: Jiayu Li (lijiayu997@gmail.com), Hanyu Li (l-hy12@outlook.com)

<!-- MARKDOWN LINKS & IMAGES -->

<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->

[contributors-shield]: https://img.shields.io/github/contributors/othneildrew/Best-README-Template.svg?style=flat-square
[contributors-url]: https://github.com/othneildrew/Best-README-Template/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/othneildrew/Best-README-Template.svg?style=flat-square
[forks-url]: https://github.com/othneildrew/Best-README-Template/network/members
[stars-shield]: https://img.shields.io/github/stars/othneildrew/Best-README-Template.svg?style=flat-square
[stars-url]: https://github.com/othneildrew/Best-README-Template/stargazers
[issues-shield]: https://img.shields.io/github/issues/othneildrew/Best-README-Template.svg?style=flat-square
[issues-url]: https://github.com/othneildrew/Best-README-Template/issues
[license-shield]: https://img.shields.io/github/license/othneildrew/Best-README-Template.svg?style=flat-square
[license-url]: https://github.com/othneildrew/Best-README-Template/blob/master/LICENSE.txt
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=flat-square&logo=linkedin&colorB=555
[linkedin-url]: https://linkedin.com/in/othneildrew
[product-screenshot]: images/screenshot.png
