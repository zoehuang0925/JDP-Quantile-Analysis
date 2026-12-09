"""分析/遮罩兩階段入口；僅讀取原始資料與上游 Repo。"""
from __future__ import annotations
import csv
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import logging
from pathlib import Path
import re
import uuid

import numpy as np
from PIL import Image

from .core import Candidate, digest_file, image_id, scan, q_label
from .plots import histogram, score_curve, score_boxplot, mask_comparison
from .settings import Settings, load_settings, quantile
from .upstream import load_upstream

LOG = logging.getLogger('quantile_analysis')


def save_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = list(dict.fromkeys((fields or []) + [k for r in rows for k in r]))
    if not headers:
        raise ValueError(f'輸出 CSV 沒有欄位：{path}')
    with path.open('w', newline='', encoding='utf-8-sig') as out:
        writer = csv.DictWriter(out, fieldnames=headers, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open('r', newline='', encoding='utf-8-sig') as file:
        return list(csv.DictReader(file))


def write_json(path: Path, value: object):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')


def _image_metadata(item, npatches: int, image_res: int) -> dict:
    path = item.path.resolve()
    sha = digest_file(path)
    with Image.open(path) as im:
        width, height = im.size
    grid = image_res // 14
    return {'part': item.part, 'source': item.source,
            'image_id': image_id(path, sha), 'image_name': item.name,
            'image_path': str(path), 'sha256': sha, 'width': width, 'height': height,
            'patch_count': npatches, 'grid_h': grid, 'grid_w': grid,
            'mask_compatible': npatches == grid*grid}


def _train_errors(train, store, pca, image_res: int, csv_path: Path):
    # 直接分批寫入 CSV；不把每張圖的所有明細再複製到 Python list。
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    collected, metadata = [], []
    with csv_path.open('w', newline='', encoding='utf-8-sig') as out:
        w = csv.DictWriter(out, fieldnames=['part', 'image_id', 'image_name', 'image_path', 'patch_index', 'patch_error'])
        w.writeheader()
        for item in train:
            errors = pca.patch_errors(store.get(item))
            meta = _image_metadata(item, len(errors), image_res)
            metadata.append(meta)
            collected.append(errors)
            w.writerows({'part': item.part, 'image_id': meta['image_id'],
                         'image_name': item.name, 'image_path': str(item.path),
                         'patch_index': i, 'patch_error': float(e)} for i, e in enumerate(errors))
    return np.concatenate(collected), metadata


def _run_part(settings: Settings, part: str, root: Path, modules) -> dict:
    conf = settings.effective_config
    partdir = root / part
    (partdir / 'csv').mkdir(parents=True, exist_ok=True)
    (partdir / 'plots').mkdir(parents=True, exist_ok=True)
    (partdir / 'intermediates' / 'candidates').mkdir(parents=True, exist_ok=True)

    train, candidates, skipped = modules.datasets.discover_data(conf, settings.train_root,
                                                                settings.candidate_root, part)
    store = modules.features.FeatureStore(conf, settings.original_repo)
    valid = store.ensure(train+candidates)
    keys = {im.key for im in valid}
    train = [im for im in train if im.key in keys]
    candidates = [im for im in candidates if im.key in keys]
    save_csv(partdir/'csv'/'invalid_images.csv', skipped + store.invalid,
             ['part','source','path','reason'])
    if not train:
        raise ValueError('無有效 Train，無法 Fit PCA')
    if not candidates:
        raise ValueError('無有效 Candidate，無法分析 Quantile')

    pca = modules.stage2.SubspacePCA(conf, settings.original_repo).fit(train, store)
    image_res = int(conf['feature_extractor']['image_res'])
    train_errors, train_meta = _train_errors(train, store, pca, image_res,
                                            partdir/'csv'/'training_patch_errors.csv')
    if not np.isfinite(train_errors).all():
        raise ValueError('Training Patch Errors 包含非有限數')
    np.save(partdir/'intermediates'/'training_patch_errors.npy', train_errors)

    meta_rows = list(train_meta)
    parsed_candidates = []
    for item in candidates:
        errors = np.asarray(pca.patch_errors(store.get(item)), dtype=np.float64)
        meta = _image_metadata(item, len(errors), image_res)
        meta_rows.append(meta)
        np.save(partdir/'intermediates'/'candidates'/f"{meta['image_id']}.npy", errors)
        parsed_candidates.append(Candidate(meta['image_id'], item.name, str(item.path), errors))
    save_csv(partdir/'csv'/'image_manifest.csv', meta_rows)

    scores, thresholds, selections = scan(train_errors, parsed_candidates,
                                         settings.quantiles, settings.k)
    save_csv(partdir/'csv'/'candidate_scores.csv', scores)
    save_csv(partdir/'csv'/'quantile_thresholds.csv', thresholds)
    save_csv(partdir/'csv'/'selected_by_quantile.csv', selections)
    histogram(train_errors, settings.highlight_quantiles,
              settings.analysis_config['visualization']['histogram_bins'],
              settings.analysis_config['visualization']['histogram_yscale'],
              partdir/'plots'/'training_error_distribution.png')
    score_curve(train_errors, parsed_candidates, settings.quantiles,
                settings.reference_q, settings.k, settings.curve_extra,
                partdir/'plots'/'candidate_score_curves.png')
    score_boxplot(scores, settings.quantiles,
                  partdir/'plots'/'candidate_score_boxplot.png')
    return {'status': 'ok', 'train_images': len(train),
            'candidate_images': len(candidates), 'invalid_images': len(skipped)+len(store.invalid),
            'pca_dim': int(pca.params['k']), 'training_patches': int(train_errors.size),
            'q_count': len(settings.quantiles), 'feature_cache_hits': store.cache_hits,
            'feature_cache_misses': store.cache_misses,
            'score_rows': len(scores), 'mask_compatible_candidates': sum(bool(m['mask_compatible']) for m in meta_rows if m['source']=='candidate')}


def analyze(config_path: str | Path) -> Path:
    settings = load_settings(config_path)
    modules = load_upstream(settings.original_repo)
    if not settings.train_root.is_dir() or not settings.candidate_root.is_dir():
        raise FileNotFoundError(f'Train/Candidate Root 不存在：{settings.train_root} / {settings.candidate_root}')
    parts = modules.datasets.discover_parts(settings.effective_config,
                                            settings.train_root, settings.candidate_root)
    if not parts:
        raise ValueError('找不到 Part')
    run_id = datetime.now(ZoneInfo('Asia/Taipei')).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:6]
    out = settings.output_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'run_config.json', {
        'run_id': run_id,
        'analysis_config_file': str(settings.config_file),
        'analysis_config': settings.analysis_config,
        'original_repo': str(settings.original_repo),
        'original_config_file': str(settings.original_config_file),
        'original_config_sha256': digest_file(settings.original_config_file),
        'original_stage2_sha256': digest_file(settings.original_repo/'image_selection'/'stage2.py'),
        'effective_config': settings.effective_config,
        'quantiles': settings.quantiles,
        'reference_quantile': settings.reference_q,
        'k': settings.k, 'curve_extra': settings.curve_extra,
        'train_root': str(settings.train_root), 'candidate_root': str(settings.candidate_root),
        'output_dir': str(out)})
    summary = {'run_id': run_id, 'status': 'running', 'parts': {}, 'errors': []}
    for part in parts:
        LOG.info('分析 Part=%s', part)
        try:
            summary['parts'][part] = _run_part(settings, part, out, modules)
        except Exception as exc:
            LOG.exception('Part=%s 分析失敗', part)
            summary['parts'][part] = {'status': 'error', 'error': f'{type(exc).__name__}: {exc}'}
            summary['errors'].append({'part': part, 'error': str(exc)})
    summary['status'] = ('completed' if not summary['errors'] else
                         'partial' if len(summary['errors']) < len(parts) else 'failed')
    write_json(out/'run_summary.json', summary)
    LOG.info('輸出位置：%s (%s)', out, summary['status'])
    if summary['status'] != 'completed':
        raise RuntimeError(f'部分 Part 失敗；詳見 {out / "run_summary.json"}')
    return out


def _run_path(settings: Settings, run_id: str | None, run_dir: str | None):
    if run_dir:
        p = Path(run_dir).expanduser().resolve()
    else:
        if not run_id or not re.fullmatch(r'\d{8}_\d{6}_[0-9a-f]{6}', run_id):
            raise ValueError('請指定有效 --run-id（或使用 --run-dir 完整路徑）')
        p = settings.output_root / run_id
    if not (p/'run_config.json').is_file():
        raise FileNotFoundError(f'找不到分析 Run：{p}')
    return p


def make_mask(config_path: str | Path, part: str, image_name: str | None,
              image_key: str | None, quantiles: list[float],
              run_id: str | None = None, run_dir: str | None = None) -> Path:
    settings = load_settings(config_path)
    root = _run_path(settings, run_id, run_dir)
    summary = json.loads((root/'run_summary.json').read_text(encoding='utf-8'))
    if summary['parts'].get(part, {}).get('status') != 'ok':
        raise ValueError(f'Part 不存在或分析失敗：{part}')
    rows = [row for row in read_csv(root/part/'csv'/'image_manifest.csv') if row['source']=='candidate']
    if (image_name is None) == (image_key is None):
        raise ValueError('只能指定 --image 或 --image-id 其中之一')
    matches = [row for row in rows if row['image_name'] == image_name] if image_name is not None else [
        row for row in rows if row['image_id'] == image_key]
    if not matches:
        raise ValueError(f'找不到 Candidate：{image_name or image_key}，請檢查 image_manifest.csv')
    if len(matches) > 1:
        ids = ', '.join(f"{x['image_id']} ({x['image_path']})" for x in matches)
        raise ValueError(f'圖片名稱重複，請使用 --image-id 指定：{ids}')
    row = matches[0]
    path = Path(row['image_path'])
    if not path.is_file() or digest_file(path) != row['sha256']:
        raise ValueError(f'原始圖片不存在或內容已改變，不能套用舊 Patch Mask：{path}')
    errors_file = root/part/'intermediates'/'candidates'/f"{row['image_id']}.npy"
    if not re.fullmatch('[0-9a-f]{20}', row['image_id']):
        raise ValueError('image_manifest.csv 的 Image ID 格式不合法')
    errors = np.load(errors_file, allow_pickle=False)
    train_errors = np.load(root/part/'intermediates'/'training_patch_errors.npy', allow_pickle=False)
    if row['mask_compatible'] != 'True':
        raise ValueError('該圖片的 Patch 數不等於預期網格，無法正確定位空間位置')
    qs = sorted(set(round(quantile(x), 12) for x in quantiles))
    if not qs or len(qs) > 12:
        raise ValueError('Mask 請指定 1～12 個 Quantile')
    alpha = float(settings.analysis_config['visualization']['mask_alpha'])
    suffix = '_'.join(q_label(q) for q in qs)
    safe_stem = re.sub(r'[^\w\-.]+', '_', path.stem, flags=re.UNICODE)[:80]
    outfile = root/part/'masks'/f'{safe_stem}_{row["image_id"][:8]}_{suffix}.png'
    mask_comparison(path, errors, train_errors, qs,
                    (int(row['grid_h']), int(row['grid_w'])), alpha, outfile)
    LOG.info('Mask 已輸出：%s', outfile)
    return outfile
