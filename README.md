# JDP Quantile Analysis — A4 High-error Ratio Sensitivity

> 獨立的正常影像 **Stage 2 Only / High-error Ratio** 分析工具。**不做異常分類**、不執行正式三篩、不修改原本的 `JDP-Image-Selection` 程式／`company.yaml`，也不複製入選圖片。
>
> 初版相容基準：`zoehuang0925/JDP-Image-Selection` v1.3，commit `2579d8ddad6aea8fe3852dbdb03f9a4d838d88c5`。若上游程式更新，應重新跑測試並確認介面與數值一致。

## 1. 實驗定義

原始正常 Training Images（**只有原始 Train**，不含 Candidates）先經 AnomalyVFM adapted DINO 特徵萃取，使用原 `image_selection.stage2.SubspacePCA` 建立 **一次** Initial PCA，並計算 Patch 的 squared L2 reconstruction errors。對分位數 `q`：

- `tau(q) = np.quantile(all_original_train_patch_errors, q)`；原始訓練 Patch Errors 為 in-sample 分布。
- `score(candidate, q) = np.mean(candidate_patch_errors > tau(q))`（嚴格大於）。
- Score 降序、**同分以圖片完整路徑字串升序**排名，選前 K 張；不使用額外選樣門檻。沒有更新 PCA。

其餘 DINO、PCA、前處理、`drop_k` 定義直接呼叫原 Repo；公司模式的 PCA 仍由其依賴的 SubspaceAD `PCAModel` 負責。每個 Part 各自建 PCA、算閾值。**Q95/曲線穩定、分數差異大並不代表正式三篩 FPR 比較好**，最後仍應使用獨立資料配合正式三篩驗證。

## 2. Server 佈署 / 環境

建議與原 Repo 同一層（非必要）：

```text
/workspace/zoe/
├── JDP-Image-Selection/       # 既有 Repo；程式和 company.yaml 不修改
└── JDP-Quantile-Analysis/    # 本 Repo；獨立 Feature Cache 與輸出
    ├── configs/company.yaml
    ├── quantile_analysis/
    ├── .cache/               # 自動產生，.gitignore 排除
    └── outputs/              # 自動產生，.gitignore 排除
```

沿用 **原本可以運行 A4 的 micromamba 環境**（PyTorch / GPU / 公司權重等依賴仍需原環境具備），然後安裝新工具：

```bash
micromamba activate jdp-selection
cd /workspace/zoe/JDP-Quantile-Analysis
pip install -e .
# 如需測試：pip install pytest
python -m pytest tests -q
```

新 Repo 只會讀取原 Repo 模組；不會執行原 Repo `main.py`、`pipeline.run`、`evaluation.py`、公司 SubspaceAD `main.py`。

## 3. 新 Config 怎麼設定？

編輯 `configs/company.yaml`。檔案內**每個選項均有中文註解**。以下是最常改的欄位：

| 你想做的事 | 修改欄位 | 範例 |
|---|---|---|
| 原 Repo 放在其他位置 | `paths.original_repo` | `/workspace/zoe/JDP-Image-Selection` |
| 指定使用原 Repo 的哪份設定 | `paths.original_config` | `image_selection/configs/company.yaml`（相對原 Repo） |
| 所有 Part | `dataset.parts` | `all` |
| 只分析一個/幾個 Part | `dataset.parts` | `[TMNV38]` 或 `[TMNV38, TMQI83]` |
| 換原始正常圖片根目錄 | `dataset.train_root` | `/absolute/train_root`；不需要覆寫則 `null` |
| 換 Candidate Pool 根目錄 | `dataset.candidate_root` | `/absolute/candidate_root`；不需要覆寫則 `null` |
| 改 Part 內的子路徑 | `dataset.train_rel`, `dataset.candidate_rel` | `train/good`, `.`；`null` 表示沿用原 Repo |
| 改 Top-K | `analysis.k` | `5` |
| Top-K 之外畫更多/更少曲線 | `analysis.curve_extra` | `3` 表示 K+3 |
| 曲線依哪一個 Q 的排名挑圖 | `analysis.reference_quantile` | `0.95` 表示 Q95 Top-(K+3) |
| Q90～Q99，每 1% | `quantile.mode/start/end/step` | `range / 0.90 / 0.99 / 0.01` |
| Q95～Q99，每 0.5% | `quantile.mode/start/end/step` | `range / 0.95 / 0.99 / 0.005` |
| 只看 Q90、Q95、Q99 | `quantile.mode/values` | `list / [0.90,0.95,0.99]` |
| 想更清楚看 Training Error 長尾 | `visualization.histogram_yscale` | `log` |
| 決定 Histogram 只標哪幾條線 | `visualization.histogram_quantiles` | `[0.90, 0.95, 0.99]` |
| 調整 Mask 顏色透明度 | `visualization.mask_alpha` | `0.55` |
| 新 Repo 獨立特徵快取位置 | `cache.feature_dir` | `./.cache/features` |
| 自訂輸出資料夾 | `output.parent_dir`, `output.folder_name` | `./outputs`, `My-Q-Experiment` |

**路徑規則：** `paths.original_config` 以 **原 Repo 根目錄** 為基準。原 Repo Config 自帶的相對路徑也依**原 Repo 根目錄**解析。新 Config 的其他相對路徑（包含 Feature Cache、輸出及覆寫資料集路徑）均以**新 Repo 根目錄**解析。原本 `company.yaml` 只讀取，所有覆寫只在記憶體內進行，不會修改檔案。

**注意：** 確保原 Repo 的 DINO/權重/CLAHE/PCA 設定是想比較的版本；若更換權重或資料，需重新跑新的 Analysis Run。Cache 及輸出不能設到原 Repo 或原始資料根目錄內。

## 4. 實際執行範例

以下指令在新 Repo 根目錄執行。

### 範例 A：20 張 Candidate，K=5，分析單一 Part 的 Q90～Q99

修改 `configs/company.yaml`：

```yaml
# 只需修改相關欄位，保留 YAML 其他原有段落
# dataset.parts: [TMNV38]
# analysis.k: 5
# analysis.curve_extra: 3
# analysis.reference_quantile: 0.95
# quantile.mode: range
# quantile.start: 0.90
# quantile.end: 0.99
# quantile.step: 0.01
# output.folder_name: Quantile-Q90-Q99-K5
```

```bash
python -m quantile_analysis analyze --config configs/company.yaml
```

每個 Quantile 對所有 20 張有效 Candidate 評分，得到 10×20=200 筆分數排名、10×5=50 個 Top-5 入選位置（可能有重複圖片），以及 3 張圖。曲線固定使用 Q95 Top-8，其餘的 20 張分數仍完整保留 CSV。**不會自動輸出 Mask，也不會複製任何 Selected/Merged 圖片。**

### 範例 B：一次分析所有 Part

`dataset.parts: all`，其他設定不變：

```bash
python -m quantile_analysis analyze --config configs/company.yaml
```

每個 Part 各自建一次 Initial PCA、計算自己的 Q 門檻與全部 Candidate 排名。會輸出各 Part 的 CSV 與圖。

### 範例 C：分析自選的 Q90、Q95、Q99

修改：

```yaml
quantile:
  mode: list
  start: 0.90                 # list 模式忽略
  end: 0.99                   # list 模式忽略
  step: 0.01                  # list 模式忽略
  values: [0.90, 0.95, 0.99]  # 只分析這三組
```

```bash
python -m quantile_analysis analyze --config configs/company.yaml
```

### 範例 D：第二次才指定要畫哪張 High-error Patch Mask

先從第一次的 `selected_by_quantile.csv`、`candidate_scores.csv` 或 `image_manifest.csv` 找圖片。第一次 Analyze 命令輸出一個 Run 目錄，例如：

```text
outputs/Quantile-Q90-Q99-K5/20261210_003000_a1b2c3/
```

假設要畫 `TMNV38` 的 `A.jpg`，比較 Q90、Q95、Q99：

```bash
python -m quantile_analysis mask \
  --config configs/company.yaml \
  --run-id 20261210_003000_a1b2c3 \
  --part TMNV38 \
  --image A.jpg \
  --quantiles Q90 Q95 Q99
```

**Mask 會使用第一次 Run 存下的 Training/Candidate Patch Errors，完全不重新執行 DINO/PCA。** 可以換圖片、Quantile 重跑多次；哪怕 Q92 未包含在第一次掃描清單中，只要 Training Patch Errors 還在，也能計算 Q92 Mask。

如果 `A.jpg` 有多筆同名圖片，會明確報錯並顯示 Image ID。此時從 `image_manifest.csv` 找唯一 ID 改用：

```bash
python -m quantile_analysis mask \
  --config configs/company.yaml \
  --run-id 20261210_003000_a1b2c3 \
  --part TMNV38 \
  --image-id 0123456789abcdef0123 \
  --quantiles 0.92 0.96 0.98
```

如果你後來更改了 `output.folder_name`，可改用 **`--run-dir` 直接指定舊 Run 的完整目錄**（取代 `--run-id`）。

```bash
python -m quantile_analysis mask \
  --config configs/company.yaml \
  --run-dir /workspace/zoe/JDP-Quantile-Analysis/outputs/Old-Experiment/20261210_003000_a1b2c3 \
  --part TMNV38 --image A.jpg --quantiles Q90 Q95 Q99
```

原始圖片如已被改動、移動或刪除，程式會中止 Mask 並提示錯誤，避免舊 Patch Error 套錯圖。

## 5. 結果檔案說明

```text
outputs/<自訂 folder_name>/<run_id>/
├── run_config.json                          # 實際分析設定、原始 Repo 來源及程式/Config SHA256
├── run_summary.json                         # 各 Part 成功狀態、有效張數、PCA 維度、Cache 命中等
└── <part>/
    ├── csv/
    │   ├── training_patch_errors.csv        # 每個原始 Training Patch 的 Error + 圖片名稱/ID/路徑
    │   ├── quantile_thresholds.csv          # 每個 Q 的 tau、零分數、唯一分數數量、K/K+1 分差
    │   ├── candidate_scores.csv             # 每個 Q × 每張有效 Candidate：Ratio、rank、selected、ID/檔名/路徑
    │   ├── selected_by_quantile.csv         # 每個 Q 的 rank_1…rank_K 原始檔名與對應 Image IDs
    │   ├── image_manifest.csv               # 圖片原始位置、SHA256、Grid、Patch 數、尺寸
    │   └── invalid_images.csv               # 無效/重複/特徵萃取失敗紀錄
    ├── plots/
    │   ├── training_error_distribution.png  # Training Error Histogram + Q90/Q95/Q99 門檻線
    │   ├── candidate_score_curves.png       # Q95 Top-(K+3) 在所有掃描 Q 下的 Ratio 曲線
    │   └── candidate_score_boxplot.png      # 所有 Candidate 在各 Q 下的 Ratio 分布
    ├── intermediates/                       # 支援第二階段 Mask，不上傳 GitHub
    │   ├── training_patch_errors.npy        # 所有 Training Patch Errors 合併序列
    │   └── candidates/<image_id>.npy         # 每張 Candidate 的完整 Patch Error、保持 Patch 次序
    └── masks/                               # 只有 mask 指令才產生
        └── <原檔名>_<image_id>_Q90_Q95_Q99.png
```

注意：Q 值高時部分圖片 Ratio 全為 0，原 Stage 2 仍會依完整路徑字串排名、選滿 Top-K（有效候選足夠時）。「入選結果相同」可能出於同分，不代表 Q 最好。若從 Q95 Top-(K+3) 之外有圖片在 Q99 入選，該圖片不會出現在曲線，但一定可在完整 CSV 找到。

## 6. GitHub / 資安提醒

- 原始資料、公司權重、DINO Cache、Patch Errors、CSV、圖片與輸出結果**不可推到 GitHub**，目前 `.gitignore` 排除常用本地資料與輸出目錄。
- `run_config.json` 包含工作站路徑、模型設定與資料位置，僅保存在本地；**不要另行加入版控**。
- 建議 GitHub Repo 建為 **Private**，即使程式本身不含公司資料。Push 前執行 `git status` 檢查 staging。
- 新工具只做探索性選樣敏感度分析，不以 Test Set 校準 Q；決定正式比較的 Q 後，再用原 Repo 選樣，並以正式三篩與獨立資料評估 FPR/Recall。

## 7. 已測試內容與限制

- 提供 unit/integration tests 驗證 Quantile 精度、排序與同分規則、兩階段 Run/Mask 機制及不需要第二次 DINO/PCA。
- 本工具沒有公司模型權重；需要在公司 Server 上實際驗收 AnomalyVFM + GPU + PCA 相容性。
- Patch Mask 依 672×672 / patch size 14 → 48×48 的 Patch 次序回投至原圖；若原 Feature 數量不符預期 Grid，會拒絕產圖，避免錯位。
- 原 Repo 的 Training/Candidate 分割與檔案去重規則會直接沿用。原始 Train/Candidate 均視為用戶已確認正常，非自動鑑別異常。
