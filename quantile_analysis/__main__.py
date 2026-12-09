"""python -m quantile_analysis analyze|mask"""
from __future__ import annotations
import argparse
import logging
import sys

from .runner import analyze, make_mask


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='JDP A4 High-error Ratio Quantile Sensitivity Analysis')
    sub = parser.add_subparsers(dest='command', required=True)
    a = sub.add_parser('analyze', help='初始 PCA 一次建模；全部候選掃描多個 Quantile')
    a.add_argument('--config', default='configs/company.yaml', help='新 Repo 分析 Config')
    m = sub.add_parser('mask', help='從既有 Run 讀取 Patch Errors；不重新執行 DINO/PCA')
    m.add_argument('--config', default='configs/company.yaml')
    where = m.add_mutually_exclusive_group(required=True)
    where.add_argument('--run-id', help='既有分析的 Run ID')
    where.add_argument('--run-dir', help='既有分析 Run 的完整目錄（Output 改名時使用）')
    m.add_argument('--part', required=True, help='Part 名稱')
    img = m.add_mutually_exclusive_group(required=True)
    img.add_argument('--image', help='原始圖片檔名（同名時請改 --image-id）')
    img.add_argument('--image-id', help='image_manifest.csv 內的唯一識別碼')
    m.add_argument('--quantiles', required=True, nargs='+', help='例如 Q90 Q95 Q99 或 0.90 0.95 0.99')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    try:
        if args.command == 'analyze':
            print(f'Analysis run: {analyze(args.config)}')
        else:
            print(f'Mask image: {make_mask(args.config, args.part, args.image, args.image_id,
                                         args.quantiles, args.run_id, args.run_dir)}')
        return 0
    except Exception as exc:
        logging.exception('執行失敗：%s', exc)
        return 1


if __name__ == '__main__':
    sys.exit(main())
