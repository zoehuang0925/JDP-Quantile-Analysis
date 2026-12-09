"""新 Repo 專用設定：不修改舊 Repo 的 YAML 或程式。"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def quantile(value: Any) -> float:
    """支援 0.95、95、'Q95'、'95%'；傳回 0 到 1 之間的分位數。"""
    raw = str(value).strip().upper()
    if raw.startswith('Q'):
        raw = raw[1:]
    if raw.endswith('%'):
        raw = raw[:-1]
    try:
        dec = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(f'不合法的 Quantile：{value!r}') from exc
    if not dec.is_finite():
        raise ValueError(f'Quantile 必須為有限數：{value!r}')
    if dec >= 1:
        dec /= 100
    if not 0 < dec < 1:
        raise ValueError(f'Quantile 必須位於 (0,1)：{value!r}')
    return float(dec)


def make_quantiles(conf: dict) -> list[float]:
    mode = conf['mode']
    if mode == 'list':
        values = [quantile(x) for x in conf['values']]
    elif mode == 'range':
        start, end = [Decimal(str(quantile(conf[x]))) for x in ('start', 'end')]
        step = Decimal(str(conf['step']))
        if not step.is_finite() or step <= 0:
            raise ValueError('quantile.step 必須是正數，並以分位比例表示，例如 0.01 = 1%')
        if end < start:
            raise ValueError('quantile.end 不能小於 start')
        values = []
        q = start
        while q <= end + Decimal('1e-12'):
            values.append(float(q))
            if len(values) > 500:
                raise ValueError('最多允許 500 個 Quantile，請增大 step')
            q += step
    else:
        raise ValueError('quantile.mode 僅支援 range 或 list')
    if not values:
        raise ValueError('Quantile 清單不可為空')
    if len(values) > 500:
        raise ValueError('最多允許 500 個 Quantile')
    # 去重且遞增：同一分位數不應重複計算。對相近的浮點數做穩定化。
    return sorted({round(float(q), 12) for q in values})


def path_from(raw: str, base: Path) -> Path:
    path = Path(str(raw)).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _is_subpath(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


@dataclass
class Settings:
    config_file: Path
    analysis_config: dict
    original_repo: Path
    original_config_file: Path
    original_config: dict
    effective_config: dict
    train_root: Path
    candidate_root: Path
    output_root: Path
    feature_cache: Path
    quantiles: list[float]
    reference_q: float
    highlight_quantiles: list[float]
    k: int
    curve_extra: int


def load_settings(path: str | Path) -> Settings:
    config_file = Path(path).expanduser().resolve()
    if not config_file.is_file():
        raise FileNotFoundError(f'找不到分析 Config：{config_file}')
    with config_file.open('r', encoding='utf-8') as file:
        cfg = yaml.safe_load(file)
    if not isinstance(cfg, dict):
        raise ValueError('新 Repo Config 必須為 YAML 物件')
    for key in ('paths', 'dataset', 'analysis', 'quantile', 'cache', 'output', 'visualization'):
        if key not in cfg or not isinstance(cfg[key], dict):
            raise ValueError(f'Config 缺少段落 {key}')

    original_repo = path_from(cfg['paths']['original_repo'], ROOT)
    original_config_file = path_from(cfg['paths']['original_config'], original_repo)
    if not (original_repo / 'image_selection' / 'stage2.py').is_file():
        raise FileNotFoundError(f'找不到原 Repo 的 image_selection/stage2.py：{original_repo}')
    if not original_config_file.is_file():
        raise FileNotFoundError(f'找不到原 Repo Config：{original_config_file}')

    # 匯入原 Repo 自己的 load_config；原 Repo 的路徑解讀基準不會被新 Repo 影響。
    from .upstream import load_upstream
    modules = load_upstream(original_repo)
    original = modules.configuration.load_config(original_config_file)
    effective = copy.deepcopy(original)
    ds = cfg['dataset']
    if ds.get('parts') is not None:
        effective['dataset']['parts'] = ds['parts']
    if ds.get('train_root') is not None:
        effective['dataset']['train_root'] = str(path_from(ds['train_root'], ROOT))
    if ds.get('candidate_root') is not None:
        effective['dataset']['candidate_root'] = str(path_from(ds['candidate_root'], ROOT))
    if ds.get('train_rel') is not None:
        effective['dataset']['train_rel'] = ds['train_rel']
    if ds.get('candidate_rel') is not None:
        effective['dataset']['candidate_rel'] = ds['candidate_rel']
    if ds.get('recursive') is not None:
        effective['dataset']['recursive'] = bool(ds['recursive'])

    k = cfg['analysis']['k']
    extra = cfg['analysis']['curve_extra']
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError('analysis.k 必須為正整數')
    if not isinstance(extra, int) or isinstance(extra, bool) or extra < 0:
        raise ValueError('analysis.curve_extra 必須是非負整數')
    reference_q = quantile(cfg['analysis']['reference_quantile'])
    quantiles = make_quantiles(cfg['quantile'])
    highlights = sorted({round(quantile(q), 12) for q in cfg['visualization']['histogram_quantiles']})
    if not isinstance(cfg['visualization']['histogram_bins'], int) or cfg['visualization']['histogram_bins'] < 5:
        raise ValueError('visualization.histogram_bins 必須是 >=5 的整數')
    if cfg['visualization']['histogram_yscale'] not in {'linear', 'log'}:
        raise ValueError('visualization.histogram_yscale 只接受 linear/log')

    feature_cache = path_from(cfg['cache']['feature_dir'], ROOT)
    out_parent = path_from(cfg['output']['parent_dir'], ROOT)
    folder = cfg['output']['folder_name']
    if not isinstance(folder, str) or folder.strip() != folder or folder in ('', '.', '..') or '/' in folder or '\\' in folder:
        raise ValueError('output.folder_name 必須是單一合法資料夾名稱')
    output_root = (out_parent / folder).resolve()
    # 防止意外覆寫舊 Repo，或將輸出/快取放入原始 Training / Candidate 來源。
    train_root = modules.configuration.resolved_path(effective['dataset']['train_root'], original_repo)
    cand_root = modules.configuration.resolved_path(effective['dataset']['candidate_root'], original_repo)
    for candidate_path, desc in ((feature_cache, 'Feature Cache'), (output_root, 'Output')):
        if _is_subpath(candidate_path, original_repo):
            raise ValueError(f'{desc} 不可放入原 Repo：{candidate_path}')
        for data_root in (train_root, cand_root):
            if _is_subpath(candidate_path, data_root):
                raise ValueError(f'{desc} 不可放入原始圖片資料夾：{candidate_path}')
    if _is_subpath(feature_cache, output_root) or _is_subpath(output_root, feature_cache):
        raise ValueError('Feature Cache 與 Output 不能互相包含')

    # 僅改變記憶體內的有效 Config，不寫回原 Repo 的 company.yaml。
    effective['selection']['mode'] = 'stage2'
    effective['selection']['k'] = k
    effective['stage2']['strategy'] = 'high_error_ratio'
    effective['stage2']['high_error_threshold_mode'] = 'train_quantile'
    effective['stage2']['high_error_quantile'] = reference_q
    effective['feature_extractor']['cache_dir'] = str(feature_cache)
    effective['visualization']['feature_plot'] = 'none'
    effective['evaluation']['enabled'] = False
    effective['output']['copy_selected'] = False
    effective['output']['copy_merged'] = False
    effective['output']['save_csv'] = True
    # 用原 Repo 的 validator 檢查在記憶體中組成的有效設定。
    # load_config 原本只接受檔案，因此以下改為相同主要欄位的手動檢查。
    if effective['dataset']['parts'] != 'all':
        parts = effective['dataset']['parts']
        if not isinstance(parts, list) or not parts or any(not isinstance(s, str) or not s or '/' in s or '\\' in s or s in ('.','..') for s in parts):
            raise ValueError('dataset.parts 應為 all 或 [part_A, part_B]')
    for relname in ('train_rel', 'candidate_rel'):
        rel = Path(effective['dataset'][relname])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError(f'dataset.{relname} 不可為絕對路徑或包含 ..')
    return Settings(config_file, cfg, original_repo, original_config_file, original, effective,
                    train_root, cand_root, output_root, feature_cache, quantiles, reference_q,
                    highlights, k, extra)
