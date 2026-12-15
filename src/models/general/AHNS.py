# -*- coding: UTF-8 -*-
"""AHNS 负采样，沿用 ReChorus 的 BPRMF 嵌入、打分和评测。

参考 Riwei-HEU/AHNS 的 modules/MF.py::adaptive_negative_sampling。
BaseRunner.fit 在 forward 前打乱物品，调用 loss 前才恢复得分顺序。
因此只在 loss 内区分正例和候选负例，验证和测试始终对所有候选打分。
"""

import math

import torch
import torch.nn.functional as F

from models.general.BPRMF import BPRMF


class AHNS(BPRMF):
    runner = 'AHNSRunner'
    extra_log_args = BPRMF.extra_log_args + [
        'candidate_size', 'alpha', 'beta', 'p', 'ahns_base', 'ahns_eps'
    ]

    @staticmethod
    def parse_model_args(parser):
        parser = BPRMF.parse_model_args(parser)
        parser.add_argument('--candidate_size', type=int, default=32,
                            help='每个训练正例的候选负例数量，覆盖 num_neg。')
        parser.add_argument('--alpha', type=float, default=1.0, help='目标得分的平移参数。')
        parser.add_argument('--beta', type=float, default=0.1, help='目标得分的缩放参数。')
        parser.add_argument('--p', type=float, default=-2.0, help='AHNS 指数参数，必须为负。')
        parser.add_argument('--ahns_eps', type=float, default=1e-6,
                            help='幂底数保护阈值及硬度统计的正例得分下限。')
        parser.add_argument('--ahns_base', choices=('clamp', 'raw'), default='clamp',
                            help='clamp 对幂底数设下限，raw 沿用作者的直接求幂，用于对照。')
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if args.candidate_size < 1:
            raise ValueError('candidate_size 必须为正整数')
        for name in ('alpha', 'beta', 'ahns_eps'):
            value = getattr(args, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} 必须为有限正数')
        if not math.isfinite(args.p) or args.p >= 0:
            raise ValueError('p 必须为有限负数')

        # 复用 GeneralModel.Dataset.actions_before_epoch 的训练负采样。
        self.num_neg = self.candidate_size = args.candidate_size
        self.alpha, self.beta, self.p = args.alpha, args.beta, args.p
        self.ahns_eps = args.ahns_eps
        self.ahns_base = args.ahns_base
        self.reset_epoch_stats()

    @torch.no_grad()
    def _select_negative(self, positive, candidates):
        base = positive + self.alpha
        below = base < self.ahns_eps
        if self.ahns_base == 'clamp':
            base = base.clamp_min(self.ahns_eps)
        target = self.beta * base.pow(self.p + 1.0)
        if not (torch.isfinite(target).all() & torch.isfinite(candidates).all()
                & torch.isfinite(positive).all()):
            raise FloatingPointError(
                'AHNS 得分或目标非有限，请检查模型、幂底数和参数 '
                f'(p={self.p}, alpha={self.alpha}, beta={self.beta}, mode={self.ahns_base})'
            )

        # 目标超出候选范围时，最近项必为相应端点。先投影可避免大目标
        # 在浮点减法中抹平候选间差异。统计时仍使用未投影的目标。
        low, high = torch.aminmax(candidates, dim=1)
        nearest = target.clamp(min=low, max=high)
        index = (candidates - nearest[:, None]).abs().argmin(dim=1)
        return index, target, below

    def loss(self, out_dict):
        scores = out_dict['prediction']
        positive, candidates = scores[:, 0], scores[:, 1:]
        index, target, below = self._select_negative(positive, candidates)
        # 只断开离散选择的梯度，保留正例和选中负例对嵌入的梯度。
        negative = candidates.gather(1, index[:, None]).squeeze(1)
        losses = F.softplus(negative - positive)
        if self.training:
            self._accumulate(positive, negative, target, below, losses)
        return losses.mean()

    def reset_epoch_stats(self):
        self._totals = None
        self._count = 0

    @torch.no_grad()
    def _accumulate(self, positive, negative, target, below, losses):
        # 论文假设正例得分为正。非正或接近零的分母只排除于硬度统计，
        # 对应样本仍参与训练。整轮按样本累加，避免末批不足时产生偏差。
        valid = positive > self.ahns_eps
        denominator = torch.where(valid, positive, 1.0)
        ratios = torch.where(valid, negative.double() / denominator, 0.0)
        batch = torch.stack([
            losses.sum(dtype=torch.float64), positive.sum(dtype=torch.float64),
            negative.sum(dtype=torch.float64), target.sum(dtype=torch.float64),
            below.sum(), valid.sum(), ratios.sum(),
        ])
        if self._totals is None:
            self._totals = batch
        else:
            self._totals.add_(batch)
        self._count += positive.numel()

    def epoch_stats(self):
        if not self._count:
            raise RuntimeError('该训练轮没有样本，无法统计 AHNS 硬度')
        loss, pos, neg, target, below, valid, hardness = self._totals.tolist()
        n = self._count
        return {
            'train_samples': n, 'train_loss': loss / n,
            'mean_positive': pos / n, 'mean_negative': neg / n,
            'mean_target': target / n, 'below_eps_count': int(below),
            'clamp_rate': below / n if self.ahns_base == 'clamp' else 0.0,
            'hardness_valid': int(valid), 'hardness_coverage': valid / n,
            'mean_hardness': hardness / valid if valid else None,
        }
