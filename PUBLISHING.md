# 將新專案放上 GitHub（建議 Private）

本 Repo **必須與原本 `JDP-Image-Selection` 分離**；請勿把它 Push 到原 Repo 的 `main` 或其他分支。

## 步驟 1 — 建立空的目標 Repository

在 GitHub 網站登入 `zoehuang0925`，新增名稱 `JDP-Quantile-Analysis` 的 **Private** Repository，建立時不要勾選初始化 README／.gitignore／License（本專案已提供必要檔案）。

> 如果打算交由 ChatGPT GitHub 連接器代為推送，請確保新 Repo 已授權 ChatGPT GitHub App 存取；否則可自行依下方指令 Push。

## 步驟 2 — 在本地／公司 Server Push

將下載的 `JDP-Quantile-Analysis.zip` 解壓縮到原 Repo 旁邊。開啟新 Repo 根目錄：

```bash
cd /workspace/zoe/JDP-Quantile-Analysis
# 請務必確認狀態中沒有公司圖片、權重或結果資料：
git init -b main
git add README.md PUBLISHING.md LICENSE-NOTICE.md .gitignore pyproject.toml requirements.txt configs quantile_analysis tests
git status
git commit -m "feat: add independent A4 quantile sensitivity analysis"
git remote add origin https://github.com/zoehuang0925/JDP-Quantile-Analysis.git
git push -u origin main
```

如果已有自己的 Git 身分與認證，Git 會使用目前環境設定。若尚未設定身分或登入，請先依 GitHub 的官方方式完成設定。不要把帳密或 Token 寫進程式、Config 或 Git remote URL。

## 步驟 3 — 下載／更新其他環境

```bash
cd /workspace/zoe
git clone https://github.com/zoehuang0925/JDP-Quantile-Analysis.git
cd JDP-Quantile-Analysis
micromamba activate jdp-selection
pip install -e .
python -m pytest tests -q
```

GitHub 沒有保存公司圖片／權重／特徵，所以實際 `analyze` 需在具有原 Repo、資料和權重的公司 Server 上執行。
