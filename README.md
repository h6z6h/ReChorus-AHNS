# AHNS 自适应负采样复现与多负例扩展

基于 [ReChorus 2.0](https://github.com/THUwangcy/ReChorus/tree/c164ec4303cc20ddcfbd1b57de366a481811d1e5) 复现 Lai 等人提出的 *Adaptive Hardness Negative Sampling for Collaborative Filtering*（AAAI 2024，[作者代码](https://github.com/Riwei-HEU/AHNS)）。我们在同一候选池上比较单负例、三负例均匀加权和三负例距离软加权，并在 MovieLens-1M 与 Amazon Grocery 上对照 BPRMF、NeuMF。

[主实验与消融结果](docs/results/README.md) · [实验配置清单](scripts/ahns_plan.csv) · [基线与数据划分](docs/baselines.md) · [模型实现](src/models/general/AHNS.py) · [单元测试](tests/test_ahns.py)

## 主要结果

下表为训练种子 $2024$、固定配置下的测试 $\mathrm{NDCG}@10$。两套数据均使用单负例 AHNS，$M=16$、$p=-2$、$\alpha=0.1$、$\beta=0.5$。每个正例与 $99$ 个候选负例共同排序。

| 数据集 | BPRMF | NeuMF | AHNS |
| --- | ---: | ---: | ---: |
| MovieLens-1M | $0.3997$ | $0.3738$ | **$0.4057$** |
| Amazon Grocery | $0.2797$ | $0.2239$ | **$0.2947$** |

多负例消融单独比较。MovieLens 上均匀加权使测试 $\mathrm{HR}@10$ 从 $0.6732$ 提高到 $0.6854$，测试 $\mathrm{NDCG}@10$ 仅提高 $0.0001$。Grocery 调参后固定 $\beta=0.3$，均匀加权在三个训练种子上都高于单负例的测试 $\mathrm{NDCG}@10$。距离软加权相对均匀加权的变化方向随种子而异。详见[逐次结果](docs/results/ahns_results.csv)和[逐轮曲线](docs/results/ahns_epochs.csv)。

## 快速复现

在 Windows PowerShell 中执行。已有 Python 3.10 环境时可从安装 PyTorch 开始。AHNS 实验使用 Python `3.10.22` 和 PyTorch `2.2.2+cpu`，依赖清单针对这里的三种模型。

```powershell
git clone https://github.com/h6z6h/ReChorus-AHNS.git
Set-Location ReChorus-AHNS
conda create -n rechorus-ahns python=3.10 pip -y
conda activate rechorus-ahns
python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

### 1. 用内置 Grocery 数据检查环境

以下命令在仓库根目录执行。先检查候选选择、损失、梯度和参数边界，再跑一轮均匀加权，验证训练、保存、重载和测试流程。此步骤无需下载 MovieLens。

```powershell
python -B -m unittest discover -s tests -v
python -B scripts/run_ahns.py --tag grocery_p2_b03_k3_uniform_s2025 --epochs 1
```

看到 `Test After Training` 和对应标签的 `best` 汇总行即完成该次运行。命令会打印本次输出目录。单轮检查仅用于确认流程。

### 2. 准备 MovieLens-1M

```powershell
python -B scripts/prepare_ml1m.py
python -B scripts/prepare_ml1m.py --verify-only
```

第一条命令读取仓库上一级的 `ml-1m.zip`，缺失时从 GroupLens 下载，核对压缩包并生成 [ML_1M_LOO](data/MovieLens_1M/README.md)。如已有处理后的数据，只需执行第二条命令核对六个文件。下载受限时，可从 [GroupLens](https://grouplens.org/datasets/movielens/1m/) 取得原始压缩包，用 `--archive` 指定位置。遇到 Windows 证书错误时，检查当前环境的证书文件，勿关闭 HTTPS 校验。

### 3. 复现两套数据的主表

```powershell
python -B scripts/run_baselines.py --dataset ML_1M_LOO
python -B scripts/run_baselines.py --dataset Grocery_and_Gourmet_Food
python -B scripts/run_ahns.py --suite main
```

基线运行和汇总方法见[基线说明](docs/baselines.md)。所有模型按验证集 $\mathrm{NDCG}@10$ 选最佳权重，再重载并复评。基线每条正例随机采一个负例。AHNS 每条正例先构建候选池，再按目标得分筛选。完整实验上限 $200$ 轮，早停参数 $10$。

### 4. 复现多负例实验

下列训练范围有重叠，按需要选一组。`--list` 只展示计划，无需训练。`summarize_ahns.py` 默认读取随仓库发布的结果，仅依赖 Python 标准库。

```powershell
python -B scripts/run_ahns.py --suite eight --list
python -B scripts/summarize_ahns.py
```

| 目标 | 运行命令 | 包含的实验 |
| --- | --- | --- |
| 复现最后八组 | `python -B scripts/run_ahns.py --suite eight` | MovieLens 两种多负例方案，Grocery 种子 $2025$、$2026$ 的三种方案 |
| 从头复现完整消融 | `python -B scripts/run_ahns.py --suite ablation` | 上述八组及四组种子 $2024$ 的历史对照，共十二组 |
| 复现全部 AHNS 实验 | `python -B scripts/run_ahns.py --suite all` | 主表、候选池、参数、数值保护和消融，按标签去重共二十四组 |

批次保存在 `runs/ahns/<北京时间戳>/`，各实验目录包含 `args.json`、`data_hashes.csv`、`epochs.csv`、`run.log` 和 `best.pt`。批次根目录另有 `ahns_results.csv` 和 `ahns_epochs.csv`。脚本将数据复制到隔离目录，运行结束后自动清理缓存。已有批次可用 `--collect-from` 重新核对，详见[结果说明](docs/results/README.md)。

## 方法与代码

[AHNS](src/models/general/AHNS.py) 继承 BPRMF 的内积打分。ReChorus 的 [BaseRunner](src/helpers/BaseRunner.py) 在前向计算前打乱物品顺序，调用损失函数前还原。因此模型在 `loss()` 中区分正例与候选负例，验证和测试保留全部评测候选。[AHNSRunner](src/helpers/AHNSRunner.py) 负责在验证结束后记录整轮统计。

令 $s^+$ 为正例得分，$s_j^-$ 为候选负例得分。默认 `clamp` 模式采用 $\varepsilon=10^{-6}$，计算目标分与候选距离

$$
t=\beta\big[\max(s^++\alpha,\varepsilon)\big]^{p+1},\qquad d_j=\lvert s_j^--t\rvert.
$$

标准版取距离最近的一项。扩展版取最近的 $k=3$ 个位置组成集合 $S$，按均匀权重 $w_j=1/k$ 或距离软权重计算逐对 BPR 损失。

$$
w_j^{\mathrm{softmax}}=\frac{\exp(-d_j/\tau)}{\sum_{i\in S}\exp(-d_i/\tau)},\qquad
L=\sum_{j\in S}w_j\,\operatorname{softplus}(s_j^--s^+).
$$

选择与权重不参与反向传播。训练候选有放回抽样，等距时按原位置顺序选择。`--candidate_size` 控制候选池，`--ahns_k` 控制参与损失的候选数，`--ahns_weighting` 指定 `uniform` 或 `softmax`，`--ahns_tau` 仅在距离软加权时生效。`--topk` 控制评测截断位置。

本项目保留上游 [MIT 许可](LICENSE)和框架说明。课程实验请优先使用本页命令。

<details>
<summary>展开 ReChorus 2.0 原版说明</summary>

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

</details>
