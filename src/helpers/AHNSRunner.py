# -*- coding: UTF-8 -*-
"""只为 AHNS 追加逐轮统计，训练、早停和保存最佳模型仍由 BaseRunner 负责。"""

import csv
import logging
from pathlib import Path
from time import perf_counter

from helpers.BaseRunner import BaseRunner


class AHNSRunner(BaseRunner):
    @staticmethod
    def parse_runner_args(parser):
        parser = BaseRunner.parse_runner_args(parser)
        parser.add_argument('--ahns_csv', default='',
                            help='逐轮统计路径，默认保存在日志同目录，文件名以 .epochs.csv 结尾。')
        return parser

    def __init__(self, args):
        super().__init__(args)
        self.csv_path = (Path(args.ahns_csv) if args.ahns_csv
                         else Path(args.log_file or 'AHNS.log').with_suffix('.epochs.csv'))
        if args.train and self.csv_path.exists():
            raise FileExistsError(f'已有训练记录 {self.csv_path}，请为本次运行指定新的 --ahns_csv 路径')
        self._pending = None
        self._started = False
        self._config = {
            'dataset': args.dataset, 'seed': args.random_seed, 'candidate_size': args.candidate_size,
            'alpha': args.alpha, 'beta': args.beta, 'p': args.p,
            'ahns_base': args.ahns_base, 'ahns_eps': args.ahns_eps,
            'ahns_k': args.ahns_k, 'ahns_weighting': args.ahns_weighting,
            'ahns_tau': args.ahns_tau,
        }

    def fit(self, dataset, epoch=-1):
        model = dataset.model
        model.reset_epoch_stats()
        start = perf_counter()
        loss = super().fit(dataset, epoch)
        elapsed = perf_counter() - start
        self._pending = {
            'epoch': epoch, **self._config, **model.epoch_stats(),
            'fit_seconds': elapsed,
        }
        return loss

    def evaluate(self, dataset, topks, metrics):
        # 训练前的测试、每轮可选的测试及加载最佳模型后的复评不写入曲线。
        if dataset.phase != 'dev' or self._pending is None:
            return super().evaluate(dataset, topks, metrics)

        # 一次排序同时计算主指标和用户指定的其他截断位置。
        cutoffs = sorted(set(topks) | set(self.topk))
        names = list(dict.fromkeys([*metrics, 'NDCG']))
        result = super().evaluate(dataset, cutoffs, names)
        row = {**self._pending, **{f'dev_{k}': v for k, v in result.items()}}
        self._write_row(row)
        self._pending = None
        return {f'{m}@{k}': result[f'{m}@{k}'] for k in topks for m in metrics}

    def _write_row(self, row):
        # 每轮写完即关闭。即使中途停止，也保留已完成的训练与验证记录。
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open('a' if self._started else 'x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not self._started:
                writer.writeheader()
                logging.info('AHNS epoch CSV: %s', self.csv_path)
            writer.writerow(row)
        self._started = True
