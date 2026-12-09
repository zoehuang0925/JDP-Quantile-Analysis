"""只讀匯入原 Repo 的已存在模組；不呼叫原 Repo CLI 或 pipeline.run。"""
from __future__ import annotations
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace


def load_upstream(original_repo: Path) -> SimpleNamespace:
    original_repo = original_repo.resolve()
    if not (original_repo / 'image_selection' / 'stage2.py').is_file():
        raise FileNotFoundError(f'原 Repo 路徑錯誤：{original_repo}')
    if 'image_selection' in sys.modules:
        package_path = Path(sys.modules['image_selection'].__file__).resolve()
        if original_repo not in package_path.parents:
            raise RuntimeError(f'目前 Python 已載入其他 image_selection Package：{package_path}；請重新啟動 Python')
    if str(original_repo) not in sys.path:
        sys.path.insert(0, str(original_repo))
    wanted = ('configuration', 'datasets', 'features', 'stage2')
    return SimpleNamespace(**{name: importlib.import_module(f'image_selection.{name}') for name in wanted})
