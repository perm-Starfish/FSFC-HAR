# FSFC on UCI HAR

本實驗依據 Boschi et al. 的 **A New Computationally Efficient Algorithm to solve Feature Selection for Functional Data Classification in High-dimensional Spaces**，ICML 2024，PMLR 235:4383–4402。使用官方 IBM/funGCN 的 FPCA 與 DAL 核心，將九通道 HAR 曲線用於上樓／下樓分類。這是新資料集上的應用實驗，不是論文高維模擬結果的重現。

實際測試結果：FSFC 選出 7／9 通道；FSFC + SVM 的 macro-F1 為 0.9247，全部通道 SVM 為 0.9404。減少 22.2% 通道的代價為 macro-F1 下降 1.58 個百分點。本次沒有證據支持 FSFC 提高準確率或端到端訓練速度。

## 重跑方式

在原本的 Anaconda Prompt 執行：

```bat
conda activate fsfc
cd /d C:\Users\ASUS\funGCN
python prepare_har.py
python run_har.py --smoke
python run_har.py
python plot_results.py
```

所有資料／輸出路徑皆相對於 repository 根目錄。既有資料位於 `data/UCI HAR Dataset`，不用重新下載。四行 Python 命令依序完成資料整理、小規模驗證、正式比較、繪圖。重跑會更新同名輸出；需要比較不同實驗時，可將相同的 `--output results/har_second` 傳給前兩支程式，再用 `plot_results.py --results results/har_second/formal` 繪圖。

採用既有 `fsfc` Conda 環境：Python 3.12.16、NumPy 2.5.5、SciPy 1.18.1、scikit-learn 1.9.1。完整版本在 [environment.json](results/har/formal/environment.json)，保留原有 requirements lock。PDF 閱讀新增的 pypdf / PyMuPDF 不參與模型運算。

## 程式與輸出

| 檔案 | 用途 |
| --- | --- |
| [prepare_har.py](prepare_har.py) | 讀九通道、篩類別、保留原始列號與 subject、固定分割與輸入檔案 SHA-256 |
| [run_har.py](run_har.py) | 訓練專用標準化／FPCA、四方法搜尋、SOFT adaptive FSFC、正式 refit、模型與預測儲存 |
| [plot_results.py](plot_results.py) | 從真實結果產生三張圖 |
| [data_summary.json](results/har/data_summary.json) | 分割統計、標籤與通道順序、來源檔案雜湊 |
| [split_manifest.csv](results/har/split_manifest.csv) | 每筆資料的官方 split、原始 1-based 列號、subject、activity 與實驗 split |
| [results.csv](results/har/formal/results.csv) | 正式測試指標、通道數、時間拆解 |
| [best_validation.json](results/har/formal/best_validation.json) | 各方法 validation 最佳參數與選取結果 |
| [validation_trials.json](results/har/formal/validation_trials.json) | 每一候選設定、分數、時間、警告、異常與收斂診斷 |
| [test_predictions.csv](results/har/formal/test_predictions.csv) | 四方法各 891 筆測試預測，保留 subject、原始列號與 decision score |
| [selected_channels.csv](results/har/formal/selected_channels.csv) | 最終 refit 通道選取結果 |
| [verification.json](results/har/formal/verification.json) | 分割、模型重新載入、預測與指標一致性檢查及程式 SHA-256 |

正式目錄中的各方法 `*_final.json` 另存 confusion matrix、FSFC 係數 norm、收斂值與平均解釋變異；`.joblib` 保存訓練均值、標準差、FPCA basis、模型、係數與通道 mask。Logistic Regression / FSFC 的 `probability_upstairs` 為 sigmoid 機率；SVM 的 decision score 未校準，機率欄留空。

## 資料及切分

| Split | Windows | Upstairs | Downstairs | Subjects |
| --- | ---: | ---: | ---: | ---: |
| Training | 1485 | 776 | 709 | 15 |
| Validation | 574 | 297 | 277 | 6 |
| Official test | 891 | 471 | 420 | 9 |

官方 train 共 2,059 筆目標類別資料，官方 test 共 891 筆。`activity_labels.txt` 中的 2 = WALKING_UPSTAIRS、3 = WALKING_DOWNSTAIRS；本程式分別編碼為 1、0，送入 DAL 時轉為 +1、-1。

固定 seed 54，以 `GroupShuffleSplit(test_size=0.25)` 把官方 train 的 21 人分成 15 人與 6 人。training subjects 為 1, 3, 5, 7, 8, 11, 14, 15, 16, 19, 22, 23, 25, 26, 30；validation 為 6, 17, 21, 27, 28, 29；test 為 2, 4, 9, 10, 12, 13, 18, 20, 24。三組交集均為空，保留資料沒有 NaN 或 infinity。

讀取 `Inertial Signals` 的 `body_acc_{x,y,z}`、`body_gyro_{x,y,z}`、`total_acc_{x,y,z}`；每個 window 128 點。內部原始陣列為 `(samples, 9, 128)`，轉給官方 FPCA 的維度為 `(9, samples, 128)`，DAL 接收 `(samples, 9*k)`，連續 k 欄代表同一通道。沒有使用 561 維手工特徵。

HAR 已做官方濾波、身體加速度分離及 50% 重疊切窗，不再重新濾波或平滑。每通道每時間點的平均與標準差只由 training 估計，validation/test 使用已儲存參數。沿用官方 `compute_coefficients_form` 對各通道的 `A.T @ A` 做 eigen-decomposition，保留 k 個最大 eigenvalues 對應的基底。沒有再次標準化 scores、whitening 或重新估計 validation/test basis。

## 選參數與官方實作差異

| 項目 | 本實驗採用方式 |
| --- | --- |
| 論文版本 | 使用新提供的 `boschi24a.pdf` ICML 正式版；較早的 `FSFC.pdf` 是 arXiv v1，不作主要引用 |
| 核心演算法 | 直接呼叫官方 `SolverLogit.solver_core`；避免 path wrapper 的內部 CV 影響指定的受試者分割 |
| 官方核心符號 | 內部 `x` 與可用來預測的係數相反；沿用官方 wrapper 的 `beta = -x`，以 `sigmoid(scores @ beta)` 預測上樓 |
| 模型 intercept | 保留官方 FSFC 無 intercept 的模型；sklearn Logistic Regression 和 SVM 沿用其 intercept。兩種線性模型不完全相同 |
| 標準化 | 公式與官方相同，但增加 fit/transform 狀態；官方範例分別標準化 train/test，本實驗禁止此做法 |
| 模型選擇 | proposal 要求的受試者分組 holdout 與最大 validation macro-F1，取代論文的五折 classification error 選擇；不調整分類 threshold |
| Adaptive 步驟 | 使用論文 Section 2.4 / 官方 SOFT 的 `std(norms)/norms`，先 unweighted DAL 再在 active set 重新求解 |
| Adaptive 選參數順序 | 對每個候選先完成 SOFT 再用 validation 評分，讓實際交付的完整 pipeline 接受選擇；論文先選 unweighted path 最佳點再做一次 adaptation |
| Hybrid | 對每個成功 FSFC 候選的通道子集搜尋 SVM，直接以整個 hybrid 的 validation macro-F1 選擇。未強制套用 standalone FSFC 最佳設定；本次恰好相同 |
| 正則化 | `M = 0.5*max_j ||A_j.T @ b|| / alpha`；`lambda1 = alpha*c_lam*M`、`lambda2 = (1-alpha)*c_lam*M`，與官方 path 一致 |
| DAL 初始步長 | unweighted `sigma=0.1*c_lam/M`、adaptive `sigma=0.05*c_lam/M`，增倍率 `max(min(10,1+10*c_lam),1.1)`，每 DAL iteration 更新；沿用官方規則 |
| 退化權重 | 若初始 active set 只有一個通道或 coefficient norms 全相同，SOFT 的標準差為零；記錄並排除，不偷偷替換成其他模型 |
| 最後重訓 | 最佳設定儲存後，合併 training/validation，重新估計標準化、FPCA、lambda scale、adaptive weights 與通道選擇，再測試一次 |

正式搜尋範圍固定為 k ∈ {3,5,8}；FSFC alpha ∈ {0.2,0.8}、c_lam ∈ {0.5,0.2,0.05,0.01}；LR 的 C ∈ {0.1,1,10}；RBF SVM 的 C ∈ {0.1,1,10}、gamma ∈ {scale,0.01,0.1}。不平衡程度小，未使用 class weights。分數完全相同時保留列舉順序的第一個設定。沒有依 test 結果擴大搜尋。

最佳設定：所有方法 k=8；LR C=10；SVM C=1、gamma=scale；FSFC alpha=0.8、c_lam=0.01；FSFC + SVM 使用相同 FSFC 設定及 C=1、gamma=scale。完整候選共 249 組（LR 9、SVM 27、FSFC 24、hybrid 189），其中 3 組 FSFC 因退化權重排除，對應的 hybrid 不執行。

## 收斂與可重現性

先用 training 的 240 筆與 validation 的 120 筆完成 smoke test，不評估官方 test。最初固定 sigma=0.005 的 smoke 失敗已存於 [initial_failure.json](results/har/smoke/initial_failure.json)。改回官方依 lambda 調整的 sigma 規則後成功；核心 DAL 沒有改寫。

正式成功候選必須通過官方 convergence flag、有限數值檢查及額外 primal group KKT 殘差檢查（正規化後 ≤ 1e-3）。DAL 和 Newton 容忍度均為 1e-6，上限分別為 150、100。最終 FSFC 初始／adaptive DAL 分別 116／113 次迭代，dual KKT 為 4.51e-7／9.69e-7；adaptive primal KKT 為 2.87e-5，relative dual gap 為 1.01e-8。

repository commit 為 `7d10ec81223ca22ec6b33dbfb95e9331132faead`。沿用執行前已存在的四個 solver SciPy `cg(tol=...)` → `cg(rtol=..., atol=0)` 相容性修正，沒有覆蓋使用者修改。差異保存於 [official_local_changes.patch](results/har/formal/official_local_changes.patch)。本實驗使用 exact linear solve，沒有走 CG 分支。數值運算限制為單執行緒，seed=54。

驗證已確認：三組 subject 不重疊；training/validation indices 完整且無交集；最終均值與標準差恰由完整官方 train 計算；transform 不改變已學得參數；四個儲存模型重新載入後完全重現各 891 筆測試預測；由預測重算的 accuracy/macro-F1 與結果表一致；最佳設定確為成功 validation 候選的最大 macro-F1。

## 實際結果與時間定義

| Method | Test accuracy | Test macro-F1 | Channels | Final pipeline seconds | Search seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7284 | 0.7275 | 9 | 0.406 | 0.758 |
| SVM | 0.9405 | 0.9404 | 9 | 0.454 | 3.599 |
| FSFC | 0.7183 | 0.7183 | 7 | 7.940 | 36.309 |
| FSFC + SVM | 0.9248 | 0.9247 | 7 | 8.031 | 49.456 |

Final pipeline seconds 包含完整官方 train 的標準化／FPCA fit、train/test transform、模型訓練（含 FSFC 初始與 adaptive selection）、test prediction。排除資料讀檔、參數搜尋、metrics 計算、模型／檔案儲存與繪圖。每方法獨立重訓，因此 hybrid 的時間包含 selector，沒有把已訓練 FSFC 當作免費前處理。

Search seconds 計入各方法所有候選 fit/predict/validation scoring（含失敗候選）與每個 k 一次前處理；hybrid 另外歸入 FSFC selector 搜尋時間。實際執行共享 FPCA 和 FSFC 候選快取，這些分攤時間不能相加當總執行時間。整段搜尋實測 wall time 54.775 秒，含進度輸出及 checkpoint writes；單一時測不是多次 benchmark 平均，重跑會有變動。

最終 FSFC 與 hybrid 都保留 `body_acc_z`, `body_gyro_x`, `body_gyro_y`, `body_gyro_z`, `total_acc_x`, `total_acc_y`, `total_acc_z`，排除 `body_acc_x`, `body_acc_y`。validation 階段保留的是 `body_acc_x`、排除 `total_acc_z`，合併重訓後交換，顯示選取有樣本依賴性。九個訊號包含由相同 accelerometer 衍生的 total/body acceleration；減少訊號欄位不等於可以少裝兩個實體感測器。

![Method comparison](results/har/formal/method_comparison.png)

![Channel selection](results/har/formal/channel_selection.png)

![Confusion matrices](results/har/formal/confusion_matrices.png)

## English report text

### Methods

We applied the FSFC method of Boschi et al. (ICML 2024), *A New Computationally Efficient Algorithm to solve Feature Selection for Functional Data Classification in High-dimensional Spaces*, to binary upstairs versus downstairs recognition in UCI HAR. Each observation comprised nine inertial signal channels sampled at 128 time points. We retained the official subject-separated test set (891 windows from nine participants) and divided the official training set into training (1,485 windows, 15 participants) and validation (574 windows, six participants) using a fixed subject-grouped split with seed 54. Pointwise channel standardization and channel-specific FPCA were estimated exclusively on the training partition. We reused the official IBM/funGCN FPCA and Dual Augmented Lagrangian solver, including the SOFT adaptive group elastic-net reweighting step. Each channel formed a group of k FPCA scores.

We compared logistic regression and an RBF SVM on all channels, standalone FSFC, and an RBF SVM restricted to FSFC-selected channels. Hyperparameters were selected by validation macro-F1 over a prespecified small grid. The complete adaptive FSFC pipeline was evaluated for each candidate; the hybrid pipeline jointly selected its FSFC and SVM settings. After fixing the settings, we refitted preprocessing and all model stages on the combined training and validation partitions and evaluated the official test set. We excluded degenerate adaptive candidates and verified solver convergence with both the official criterion and an independent primal group KKT check. Runtime measurements include final preprocessing, fitting and prediction, with hyperparameter search reported separately.

### Results and discussion

The all-channel SVM achieved the highest test accuracy (0.9405) and macro-F1 (0.9404). FSFC selected seven of nine channels, and the FSFC + SVM pipeline achieved accuracy 0.9248 and macro-F1 0.9247. Thus, a 22.2% reduction in channel count was accompanied by a 1.58 percentage-point reduction in macro-F1 relative to the full SVM. Standalone FSFC achieved macro-F1 0.7183, compared with 0.7275 for logistic regression. Final pipeline runtimes were 0.406 s for logistic regression, 0.454 s for SVM, 7.940 s for FSFC and 8.031 s for FSFC + SVM. FSFC therefore provided a modest channel reduction but did not improve predictive performance or end-to-end runtime in this experiment.

These findings concern a low-dimensional problem with only nine functional variables, unlike the high-dimensional settings motivating FSFC. The strong RBF SVM results relative to both linear models suggest that nonlinear relationships in the FPCA representation are useful for this task, although this experiment does not isolate the mechanism. All selected configurations used eight components per channel, the upper boundary of the grid; on the final training set, these components explained an average of 63.54% of standardized channel variation. The restricted grid may therefore limit the linear models. Channel membership also changed after refitting despite the selected count remaining seven. A single validation partition, nine test participants, and correlated overlapping windows limit claims about selection stability and statistical equivalence. No significance or noninferiority claim is made, and no hyperparameters were revised after inspecting test results.

### Reference

Boschi, T., Bonin, F., Ordonez-Hurtado, R., Pascale, A., & Epperlein, J. P. (2024). A New Computationally Efficient Algorithm to solve Feature Selection for Functional Data Classification in High-dimensional Spaces. *Proceedings of the 41st International Conference on Machine Learning*, PMLR, 235, 4383–4402. https://proceedings.mlr.press/v235/boschi24a.html
