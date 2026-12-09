"""僅視覺化現有分析數值；不改變排名、不建 PCA。"""
from __future__ import annotations
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .core import Candidate, q_label, rank_for_q


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def histogram(train_errors: np.ndarray, quantiles: list[float], bins: int,
              yscale: str, path: Path):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.hist(train_errors, bins=bins, alpha=0.8, edgecolor='white')
    for q in quantiles:
        tau = float(np.quantile(train_errors, q))
        ax.axvline(tau, linestyle='--', linewidth=1.7, label=f'{q_label(q)} : tau={tau:.6g}')
    ax.set_title('Original Training Patch Reconstruction Error Distribution')
    ax.set_xlabel('Squared L2 Reconstruction Error')
    ax.set_ylabel('Training Patch Count')
    ax.set_yscale(yscale)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.15)
    _save(fig, path)


def score_curve(train_errors: np.ndarray, candidates: list[Candidate], q_values: list[float],
                reference_q: float, k: int, extra: int, path: Path):
    _, ref_rows = rank_for_q(train_errors, candidates, reference_q, k)
    selected = ref_rows[:min(len(ref_rows), k+extra)]
    if not selected:
        return
    lookup = {c.image_id: c for c in candidates}
    taus = [float(np.quantile(train_errors, q)) for q in q_values]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for row in selected:
        errors = lookup[row['image_id']].errors
        values = [float(np.mean(errors > tau)) * 100 for tau in taus]
        # 同名圖片用 ID 確保圖例不歧義。
        label = f"{row['image_name']} [Q{reference_q*100:g} rank {row['rank']}; {row['image_id'][:6]}]"
        ax.plot([q*100 for q in q_values], values, marker='o', markersize=3.5,
                linewidth=1.6, label=label)
    ax.set_title(f'Candidate High-error Ratio vs Quantile — {q_label(reference_q)} Top-{len(selected)}')
    ax.set_xlabel('Training Error Quantile (%)')
    ax.set_ylabel('High-error Patch Ratio (%)')
    ax.set_ylim(-2, 102)
    stride = max(1, math.ceil(len(q_values)/16))
    ax.set_xticks([q * 100 for q in q_values[::stride]])
    ax.grid(alpha=0.20)
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=8)
    _save(fig, path)


def score_boxplot(scores: list[dict], quantiles: list[float], path: Path):
    grouped = [[row['score']*100 for row in scores if abs(row['q']-q)<1e-11]
               for q in quantiles]
    if not all(grouped):
        return
    fig, ax = plt.subplots(figsize=(min(22, max(9, len(quantiles)*0.5)), 5.5))
    ax.boxplot(grouped, showmeans=True, showfliers=True)
    stride = max(1, math.ceil(len(quantiles)/18))
    ticks = list(range(1, len(quantiles)+1, stride))
    ax.set_xticks(ticks)
    ax.set_xticklabels([q_label(quantiles[i-1]) for i in ticks], rotation=45 if len(quantiles)>14 else 0)
    ax.set_title('High-error Ratio Distribution — All Valid Candidates')
    ax.set_xlabel('Training Error Quantile')
    ax.set_ylabel('Candidate High-error Ratio (%)')
    ax.set_ylim(-2, 102)
    ax.grid(axis='y', alpha=0.2)
    _save(fig, path)


def mask_comparison(image_path: Path, cand_errors: np.ndarray, train_errors: np.ndarray,
                    quantiles: list[float], grid_hw: tuple[int, int], alpha: float,
                    output_path: Path):
    h, w = grid_hw
    if cand_errors.size != h*w:
        raise ValueError(f'Patch Error 數量 {cand_errors.size} 與記錄的 Grid {h}x{w} 不符，不能繪製位置 Mask')
    if not 0 < alpha <= 1:
        raise ValueError('Mask alpha 必須位於 (0,1]')
    with Image.open(image_path) as im:
        original = np.asarray(im.convert('RGB'))
    total = len(quantiles) + 1
    cols = min(total, 3)
    rows = math.ceil(total / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(cols*4.2, rows*4))
    axes = np.asarray(axs).reshape(-1)
    for ax in axes:
        ax.axis('off')
    axes[0].imshow(original)
    axes[0].set_title('Original Image')
    for idx, q in enumerate(quantiles, 1):
        tau = float(np.quantile(train_errors, q))
        mask = (cand_errors > tau).reshape(h, w)
        scaled = Image.fromarray((mask*255).astype('uint8')).resize(
            (original.shape[1], original.shape[0]), resample=Image.Resampling.NEAREST)
        overlay = np.zeros((*original.shape[:2], 4), dtype=np.float32)
        overlay[..., 0] = 1.0  # 紅色區域代表 Error > tau
        overlay[..., 3] = (np.asarray(scaled)>0)*alpha
        ax = axes[idx]
        ax.imshow(original)
        ax.imshow(overlay, interpolation='nearest')
        ax.set_title(f'{q_label(q)} | tau={tau:.5g} | {mask.sum()}/{mask.size} ({100*mask.mean():.2f}%)')
    fig.suptitle(image_path.name, fontsize=12)
    _save(fig, output_path)
