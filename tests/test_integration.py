"""不需公司權重/GPU：用同介面的假上游 Repo 做整體流程驗證。"""
from pathlib import Path
import csv
import json
import sys

import numpy as np
from PIL import Image
import pytest
import yaml

from quantile_analysis.runner import analyze, make_mask


def _make_fake_upstream(root: Path):
    package = root/'image_selection'
    package.mkdir(parents=True)
    (package/'__init__.py').write_text('')
    (package/'stage2.py').write_text('''
import numpy as np
class SubspacePCA:
    def __init__(self, conf, cwd):
        self.params = None
    def fit(self, train, store):
        # 測試專用 PCA 替身；真正執行時匯入原 Repo 的 SubspacePCA
        self.params={'k':2}
        return self
    def patch_errors(self, features):
        features=np.asarray(features)
        return features[:,0]**2 + features[:,1]**2
''')
    (package/'configuration.py').write_text('''
from pathlib import Path
import yaml

def load_config(path):
    with open(path,encoding='utf-8') as file:
        return yaml.safe_load(file)

def resolved_path(raw, base):
    path=Path(raw)
    return (path if path.is_absolute() else Path(base)/path).resolve()
''')
    (package/'datasets.py').write_text('''
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class ImageItem:
    path: Path
    part: str
    source: str
    @property
    def key(self): return str(self.path.resolve())
    @property
    def name(self): return self.path.name

def discover_parts(conf, train_root, cand_root):
    configured=conf['dataset']['parts']
    if configured == 'all':
        return sorted(p.name for p in Path(cand_root).iterdir() if p.is_dir())
    return list(configured)

def discover_data(conf, train_root, cand_root, part):
    ds=conf['dataset']
    t=Path(train_root)/part/ds['train_rel']
    c=Path(cand_root)/part/ds['candidate_rel']
    train=[ImageItem(p.resolve(),part,'train') for p in sorted(t.glob('*.png'))]
    cand=[ImageItem(p.resolve(),part,'candidate') for p in sorted(c.glob('*.png'))]
    return train,cand,[]
''')
    (package/'features.py').write_text('''
from pathlib import Path
import numpy as np
from PIL import Image
class FeatureStore:
    def __init__(self, conf, cwd):
        self.conf=conf
        self.cache_hits=0
        self.cache_misses=0
        self.invalid=[]
        self.cache=Path(conf['feature_extractor']['cache_dir'])
        self.cache.mkdir(parents=True,exist_ok=True)
    def ensure(self, items):
        self.cache_misses += len(items)
        return items
    def get(self, item):
        with Image.open(item.path) as img:
            x=float(img.convert('L').getpixel((0,0)))/255
        return np.array([[x,0],[x*.8,0],[x*.4,0],[x*.2,0]],dtype=float)
''')
    (root/'configs').mkdir()
    config={
        'dataset':{'parts':'all','train_root':'unused','candidate_root':'unused',
                   'train_rel':'train/good','candidate_rel':'.','recursive':False},
        'feature_extractor':{'backend':'public_dinov2','image_res':28,'cache_dir':'unused',
                             'batch_size':1,'public':{}},
        'selection':{'mode':'stage1_stage2','k':5},
        'stage2':{'strategy':'p90','high_error_threshold_mode':'train_quantile',
                  'high_error_quantile':0.95},
        'pca':{'pca_ev':.99,'pca_dim':None,'whiten':False,'drop_k':0},
        'visualization':{'feature_plot':'pca'},
        'evaluation':{'enabled':False},
        'output':{'copy_selected':True,'copy_merged':True,'save_csv':True}
    }
    (root/'configs'/'company.yaml').write_text(yaml.safe_dump(config))
    return root


def test_analyze_then_mask_no_repeat_and_integrity(tmp_path, monkeypatch):
    # 防止其他測試環境已有同名 image_selection 模組。
    for n in list(sys.modules):
        if n == 'image_selection' or n.startswith('image_selection.'):
            monkeypatch.delitem(sys.modules,n)
    original = _make_fake_upstream(tmp_path/'upstream')
    train_root=tmp_path/'input_train'
    cand_root=tmp_path/'input_candidate'
    for part in ['PART_A','PART_B']:
        t=train_root/part/'train'/'good'
        c=cand_root/part
        t.mkdir(parents=True)
        c.mkdir(parents=True)
        for i,value in enumerate([3,9]):
            Image.new('RGB',(28,28),(value,)*3).save(t/f'train_{i}.png')
        for i,value in enumerate([20,40,60,80,100,120]):
            Image.new('RGB',(28,28),(value,)*3).save(c/f'candidate_{i}.png')
    config={
        'paths':{'original_repo':str(original),'original_config':'configs/company.yaml'},
        'dataset':{'parts':'all','train_root':str(train_root),'candidate_root':str(cand_root),
                   'train_rel':None,'candidate_rel':None,'recursive':None},
        'analysis':{'k':2,'curve_extra':3,'reference_quantile':.95},
        'quantile':{'mode':'list','start':.9,'end':.99,'step':.01,'values':[.9,.95,.99]},
        'cache':{'feature_dir':str(tmp_path/'new_cache')},
        'visualization':{'histogram_quantiles':[.9,.95,.99],
                         'histogram_bins':10,'histogram_yscale':'linear','mask_alpha':.5},
        'output':{'parent_dir':str(tmp_path/'out'),'folder_name':'Quantile-Experiment'}
    }
    cfgpath=tmp_path/'new_config.yaml'
    cfgpath.write_text(yaml.safe_dump(config),encoding='utf-8')
    run=analyze(cfgpath)
    assert (run/'run_summary.json').is_file()
    original_cfg_snapshot=(original/'configs'/'company.yaml').read_bytes()
    assert json.loads((run/'run_summary.json').read_text())['status']=='completed'
    for part in ['PART_A','PART_B']:
        pp=run/part
        rows=list(csv.DictReader((pp/'csv'/'candidate_scores.csv').open(encoding='utf-8-sig')))
        assert len(rows)==18
        assert sum(row['selected']=='True' for row in rows)==6
        assert (pp/'plots'/'training_error_distribution.png').is_file()
        assert (pp/'plots'/'candidate_score_curves.png').is_file()
        assert (pp/'plots'/'candidate_score_boxplot.png').is_file()
        assert len(list((pp/'intermediates'/'candidates').glob('*.npy')))==6
        assert not (pp/'masks').exists()
        assert len(list((pp/'csv').glob('*.csv')))==6

    mask=make_mask(cfgpath,part='PART_A',image_name='candidate_4.png',image_key=None,
                   quantiles=['Q90','Q95','Q99'],run_dir=str(run))
    assert mask.is_file() and mask.stat().st_size>500
    # 可以指定第一輪未掃描的 Quantile，依舊不需要第二次 DINO/PCA。
    mask2=make_mask(cfgpath,part='PART_A',image_name='candidate_4.png',image_key=None,
                    quantiles=['Q92','Q98'],run_dir=str(run))
    assert mask2.is_file()
    assert (original/'configs'/'company.yaml').read_bytes()==original_cfg_snapshot
    assert not (original/'image_selection'/'.cache').exists()
    # 同名圖片不能自動猜測；必須改用 manifest 的唯一 Image ID。
    manifest_path=run/'PART_A'/'csv'/'image_manifest.csv'
    records=list(csv.DictReader(manifest_path.open(encoding='utf-8-sig')))
    for record in records:
        if record['image_name']=='candidate_3.png':
            record['image_name']='candidate_4.png'  # 模擬同 Part 不同路徑同名
    with manifest_path.open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    with pytest.raises(ValueError,match='名稱重複'):
        make_mask(cfgpath,'PART_A','candidate_4.png',None,['Q95'],run_dir=str(run))
    unique_id=next(r['image_id'] for r in records if r['image_path'].endswith('candidate_4.png'))
    assert make_mask(cfgpath,'PART_A',None,unique_id,['Q95'],run_dir=str(run)).is_file()
    # 修改來源圖片後，舊 Run Mask 必須拒絕。
    Image.new('RGB',(28,28),(250,)*3).save(cand_root/'PART_A'/'candidate_4.png')
    with pytest.raises(ValueError,match='內容已改變'):
        make_mask(cfgpath,'PART_A',None,unique_id,['Q95'],run_dir=str(run))

    # 清除假上游 Package，避免影響其他 tests。
    for name in list(sys.modules):
        if name == 'image_selection' or name.startswith('image_selection.'):
            monkeypatch.delitem(sys.modules,name)
