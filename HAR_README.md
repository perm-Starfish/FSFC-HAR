# UCI HAR：FSFC 特徵選擇與分類實驗

本專案將 FSFC（Feature Selection for Functional Classification）應用於 UCI HAR 的「上樓／下樓」二元分類，比較保留全部訊號與選取部分通道後的預測表現及運算成本。

本文件依照目前程式與已保存結果整理。完整歷史紀錄與英文報告段落保留於 [HAR_README_old.md](./HAR_README_old.md)。本次僅重整文件，不修改模型程式或既有結果。

## 1. 實驗概覽

| 階段 | 內容 | 執行入口 | 輸出目錄 |
| --- | --- | --- | --- |
| 資料準備 | 讀取慣性訊號、篩選活動、建立受試者分組切分 | [prepare_har.py](./prepare_har.py) | [results/har/](./results/har/) |
| 基礎實驗 | FPCA + Logistic Regression、FPCA + SVM、FSFC、FSFC + SVM | [run_har.py](./run_har.py) | [formal/](./results/har/formal/) |
| Raw SVM 擴充 | 標準化原始曲線，不做 FPCA | [run_raw_svm.py](./run_raw_svm.py) | [extended/](./results/har/extended/) |
| FPCA 最佳化 | 較高 FPCA 維度、三折受試者分組 CV | [optimize_har.py](./optimize_har.py) | [optimization/](./results/har/optimization/) |
| 時序模型 | LSTM 與 FSFC + LSTM，三個訓練 seed | [run_lstm_har.py](./run_lstm_har.py) | [lstm/](./results/har/lstm/) |
| 基礎結果繪圖 | 從結果檔產生比較圖與混淆矩陣 | [plot_results.py](./plot_results.py) | 由 `--results` 指定 |

FSFC 選擇的是整個訊號通道，不是個別時間點；FSFC + SVM 是以所選通道的 FPCA scores 訓練 SVM。LSTM 則保留 128 點時間軸，FPCA 只用於其 FSFC selector。

## 2. 環境與資料

### Python 環境

以下指令使用 **Anaconda Prompt（cmd 語法）**，並從本專案根目錄執行。若使用 worktree，請將下方路徑換成該 worktree 根目錄。

```bat
rem 已有 fsfc 環境時，直接啟用即可
conda activate fsfc
cd /d C:\Users\ASUS\funGCN
```

若尚未建立環境，可使用以下安裝流程：

```bat
rem 建立獨立環境，並安裝目前 checkout 的本機程式
conda create -n fsfc python=3.12 -y
conda activate fsfc
python -m pip install -e .
python -m pip install joblib threadpoolctl
python -m pip check
```

主要依賴為 NumPy、SciPy、pandas、scikit-learn、Matplotlib、joblib、threadpoolctl，以及 LSTM 使用的 PyTorch；套件需求見 [setup.py](./setup.py)。

[requirements-lock.txt](./requirements-lock.txt) 是既有環境的版本快照，其中包含指向 IBM 上游 commit 的 editable 安裝項目。它不是跨平台的安裝保證；直接安裝可能改用上游版本，而非本專案的本機修改。重現既有結果時，也應參考各階段保存的環境資訊，例如 [formal/environment.json](./results/har/formal/environment.json)。上述一般安裝流程不保證產生完全相同的數值或耗時。

### UCI HAR 資料位置

請自行取得並解壓 UCI HAR Dataset；準備程式不會自動下載。預設位置為 [data/UCI HAR Dataset/](<./data/UCI HAR Dataset/>)，應包含：

```text
data/UCI HAR Dataset/
  activity_labels.txt
  train/
    y_train.txt
    subject_train.txt
    Inertial Signals/     # 九個 *_train.txt 訊號檔
  test/
    y_test.txt
    subject_test.txt
    Inertial Signals/     # 九個 *_test.txt 訊號檔
```

資料放在其他位置時，可在資料準備階段使用 `--data-dir`；例如：

```bat
rem 指定外部資料目錄，產生後續程式所需的 prepared.npz
python prepare_har.py --data-dir "D:\datasets\UCI HAR Dataset"
```

## 3. 執行步驟

**執行順序：資料準備 → 基礎實驗 → Raw SVM → FPCA 最佳化 → LSTM。**

同一路徑重跑可能覆寫該階段的輸出。若需保留已發表的結果，請先另行備份輸出目錄。`--smoke` 用於縮小資料／搜尋規模的流程檢查，不能取代正式實驗，也不代表完全不會讀取或評估 test。

### 3.1 資料準備與基礎實驗

```bat
rem 產生資料陣列、切分清單及資料摘要
python prepare_har.py

rem 先確認縮小規模的 FSFC 流程，再執行正式搜尋與 refit
python run_har.py --smoke
python run_har.py

rem 讀取正式結果產生圖表
python plot_results.py --results results/har/formal
```

### 3.2 Raw SVM baseline

此階段依賴已完成的基礎正式實驗，將原有模型結果與新增 Raw SVM 整合，不重新訓練原有模型。

```bat
rem 需要 prepared.npz 與 formal 輸出；僅完成 run_har.py --smoke 不足以取代前置作業
python run_raw_svm.py --smoke
python run_raw_svm.py
python plot_results.py --results results/har/extended
```

### 3.3 較高維度 FPCA 最佳化

```bat
rem smoke 與正式實驗分別寫入 optimization_smoke 與 optimization
python optimize_har.py --smoke
python optimize_har.py
```

此腳本自行產生圖表。正式搜尋使用 `k ∈ {8,16,24,32}`、SVM `C ∈ {0.1,1,10}`、`gamma=scale`；FSFC 固定 `alpha=0.8`、`c_lam=0.01`。依三折平均 validation macro-F1 選模，再使用完整 official train 重訓。

### 3.4 LSTM 比較

必須先完成前述正式階段，尤其是 [optimization/cv_manifest.csv](./results/har/optimization/cv_manifest.csv) 與 [optimization/best_cv.json](./results/har/optimization/best_cv.json)。LSTM 重用其 folds 與 standalone FSFC 設定；只有 optimization smoke 輸出並不足夠。

```bat
rem 先確認 LSTM 流程，再執行正式 CV 與三個 seed 的重訓
python run_lstm_har.py --smoke
python run_lstm_har.py
```

此腳本自行產生比較圖、學習曲線與混淆矩陣。模型採兩層、每層 50 hidden units 的標準 PyTorch LSTM，batch size 32、Adam、CPU deterministic algorithms、gradient clipping norm 1。正式 CV 比較 learning rate 0.001／0.003，上限 60 epochs，validation macro-F1 early stopping patience 為 8。選定 learning rate 後，以三折最佳 epoch 的中位數決定最終訓練長度，再以 seeds 54／55／56 重訓；不使用 test 決定停止時機。

### 3.5 使用另一個輸出根目錄

資料準備、基礎實驗與 Raw SVM 支援 `--output`，必須一致指定：

```bat
rem 保留原結果，將這三個階段寫入另一個根目錄
python prepare_har.py --output results/har_second
python run_har.py --output results/har_second
python run_raw_svm.py --output results/har_second
python plot_results.py --results results/har_second/extended
```

目前 FPCA 最佳化與 LSTM 腳本固定讀寫 [results/har/](./results/har/)，只支援 `--smoke`，沒有 `--output` 選項。

## 4. 資料與評估設計

每筆觀測包含 9 個通道、每通道 128 點，不使用 HAR 預先計算的 561 維特徵。通道為 `body_acc_{x,y,z}`、`body_gyro_{x,y,z}`、`total_acc_{x,y,z}`；陣列形狀為 `(samples, 9, 128)`。

| 基礎實驗切分 | Windows | 上樓 | 下樓 | 受試者數 |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,485 | 776 | 709 | 15 |
| Validation | 574 | 297 | 277 | 6 |
| Official test | 891 | 471 | 420 | 9 |

- 官方活動 2（上樓）編碼為 1，活動 3（下樓）為 0；DAL 使用 `2 * label - 1`。
- 基礎實驗以 seed 54 的 `GroupShuffleSplit(test_size=0.25)` 切分 official train；training、validation、test 受試者互不重疊。
- FPCA 最佳化與 LSTM 改用 official train 的 21 位受試者做三折 CV，每折 14 位訓練、7 位驗證；不等同於上表的單次 holdout。
- 標準化、FPCA、FSFC 通道選擇僅在當次訓練資料 fit，再套用至 validation／test。設定選定後，在完整 official train（2,059 筆）重新 fit。
- FPCA 使用各通道訓練資料的特徵分解；FSFC 使用官方 DAL solver 與 SOFT adaptive reweighting。失敗或退化的候選會記錄並排除，不放寬收斂門檻。

資料來源雜湊、標籤與受試者清單可查看 [data_summary.json](./results/har/data_summary.json) 及 [split_manifest.csv](./results/har/split_manifest.csv)。

## 5. 已保存的實驗結果

以下是既有結果檔的摘要，不是本次文件更新重新跑出的結果。

### 基礎實驗與 Raw SVM 擴充

來源：[extended/results.csv](./results/har/extended/results.csv)。

| 方法 | Test accuracy | Test macro-F1 | 通道數 | Final pipeline（秒） |
| --- | ---: | ---: | ---: | ---: |
| Raw SVM | 0.9562 | 0.9562 | 9 | 1.639 |
| Logistic Regression（FPCA） | 0.7284 | 0.7275 | 9 | 0.406 |
| FPCA + SVM | 0.9405 | 0.9404 | 9 | 0.454 |
| FSFC | 0.7183 | 0.7183 | 7 | 7.940 |
| FSFC + SVM | 0.9248 | 0.9247 | 7 | 8.031 |

FPCA 方法選定每通道 `k=8`。FSFC + SVM 減少 22.2% 通道，但 macro-F1 比全通道 FPCA + SVM 低約 1.58 個百分點，且未降低整體運算時間。

### 較高維度 FPCA 最佳化

來源：[optimization/results.csv](./results/har/optimization/results.csv)。

| 方法 | k / SVM C | CV macro-F1 ± SD | Test accuracy | Test macro-F1 | 通道數 | Final pipeline（秒） |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FPCA + SVM | 24 / 10 | 0.9866 ± 0.0160 | 0.9551 | 0.9550 | 9 | 0.503 |
| FSFC | 16 / — | 0.7687 ± 0.0464 | 0.7026 | 0.7006 | 7 | 12.532 |
| FSFC + SVM | 32 / 10 | 0.9833 ± 0.0159 | 0.9506 | 0.9505 | 8 | 20.130 |

此處 SD 是三個 folds 的 population SD。一個 `k=24` 的 FSFC fold 未通過收斂檢查，依賴該 selector 的設定被排除；詳見 [fold_diagnostics.json](./results/har/optimization/fold_diagnostics.json)。

### LSTM（時序 HAR adaptation）

來源：[lstm/results.csv](./results/har/lstm/results.csv) 與 [results_by_seed.csv](./results/har/lstm/results_by_seed.csv)。

| 方法 | Test accuracy mean ± SD | Test macro-F1 mean ± SD | 通道數 | LR / epochs | Mean final pipeline（秒） |
| --- | --- | --- | ---: | --- | ---: |
| LSTM | 0.9596 ± 0.0090 | 0.9594 ± 0.0092 | 9 | 0.003 / 6 | 11.270 |
| FSFC + LSTM | 0.9574 ± 0.0195 | 0.9572 ± 0.0195 | 7 | 0.003 / 8 | 26.743 |

此處 SD 是三個訓練 seeds 的 population SD，不是信賴區間，也不是 CV fold SD。FSFC + LSTM 的 seed-specific macro-F1 約為 0.9360–0.9831，不宜只呈現最佳一次。兩者輸入均為標準化時序曲線；這不是原論文 FPC-input、ReLU r-LSTM 的逐項重現。

## 6. 輸出與驗證

| 檔案／目錄 | 用途 |
| --- | --- |
| [prepared.npz](./results/har/prepared.npz) | 曲線、標籤、subject 與切分索引；由資料準備產生 |
| [formal/](./results/har/formal/) | 初始四種方法的結果、模型、預測與搜尋紀錄 |
| [extended/](./results/har/extended/) | Raw SVM 與原方法的整合比較 |
| [optimization/](./results/har/optimization/) | 三折 CV、最佳參數、fold 診斷與較高維度結果 |
| [lstm/](./results/har/lstm/) | CV、各 seed 結果、學習曲線與模型 |
| [formal/verification.json](./results/har/formal/verification.json) | 切分、模型重載預測一致性及相關驗證 |
| [optimization/verification.json](./results/har/optimization/verification.json) | 最佳化實驗的結果驗證 |
| [lstm/verification.json](./results/har/lstm/verification.json) | LSTM 實驗的結果驗證 |

各階段的結果目錄包含其適用的搜尋紀錄、最佳設定、預測與環境資訊。解讀數值時應對照同一階段的檔案；SVM decision score 不是機率。

## 7. 常見問題與解讀限制

- **找不到輸入資料**：確認工作目錄是專案根目錄，且資料解壓後沒有多包一層資料夾；或使用 `--data-dir`。
- **找不到 prepared.npz**：先執行資料準備。**找不到 formal／optimization 檔案**：依第 3 節順序完成正式階段，不能以 smoke 取代。
- **缺少套件**：確認啟用的是安裝依賴的環境，並以 `python -m pip check` 檢查。
- **FSFC 收斂失敗**：先查看該階段的搜尋／fold 診斷，不應直接把失敗候選當有效結果。既有 SciPy 相容性修改見 [official_local_changes.patch](./results/har/formal/official_local_changes.patch)。
- **時間比較**：Final pipeline 包含前處理、模型訓練與 test 預測，FSFC pipeline 包含 selector 成本；不含超參數搜尋。Raw SVM 在較晚一次執行中量測，LSTM 是三個 seeds 的平均，不能當作相同條件下的重複 benchmark。
- **探索性質**：Raw SVM、較高維度 FPCA 與 LSTM 都是在檢視早期 test 後追加。雖然設定使用 validation／CV 選擇，仍不應宣稱為全新、未接觸的確認性測試。
- **結論範圍**：只有九個功能變數；視窗重疊且 test 只有九位受試者。不同階段的驗證設計與搜尋範圍不同，不應將歷史進步只歸因於 k，也不宣稱統計優越、等效或非劣性。移除訊號通道不等於可移除同等數量的實體感測器。

## 8. 參考資料

- Boschi et al. (2024), *A New Computationally Efficient Algorithm to solve Feature Selection for Functional Data Classification in High-dimensional Spaces*, ICML／PMLR 235:4383–4402：[論文頁面](https://proceedings.mlr.press/v235/boschi24a.html)。
- 上游程式：[IBM/funGCN](https://github.com/IBM/funGCN)。本專案沿用其 FPCA／DAL 核心，但採用自己的 HAR 分組評估與擴充實驗設計。
- 完整舊版說明：[HAR_README_old.md](./HAR_README_old.md)。
