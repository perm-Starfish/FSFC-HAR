# FSFC on UCI HAR

## 新增 LSTM 分支：HAR temporal adaptation

**已完成 smoke、12組CV候選及兩方法各3個seed的正式重訓。** 最終結果如下；±是三個seed的population SD，不是confidence interval。

| Method | Test accuracy mean ± SD | Test macro-F1 mean ± SD | Channels | LR / epochs | Mean final pipeline |
| --- | --- | --- | ---: | --- | ---: |
| LSTM | 0.9596 ± 0.0090 | 0.9594 ± 0.0092 | 9 | .003 / 6 | 11.270 s |
| FSFC + LSTM (temporal) | 0.9574 ± 0.0195 | 0.9572 ± 0.0195 | 7 | .003 / 8 | 26.743 s |

三折CV的最佳平均F1：LSTM .9842±.0144、FSFC+LSTM .9808±.0099（此處SD跨fold，與test跨seed SD不同）。CV搜尋共270.058s。所有候選正常完成；各fold和final FSFC均通過DAL/KKT檢查。六個保存模型重載後重現各891筆預測，合計5,346筆；舊實驗輸出雜湊未變。

| Seed | LSTM test macro-F1 | FSFC + LSTM test macro-F1 |
| --- | ---: | ---: |
| 54 | .9561 | .9831 |
| 55 | .9719 | .9360 |
| 56 | .9502 | .9523 |

平均而言，FSFC+LSTM少用22.2%通道，macro-F1低0.23個百分點，但變動較大、總流程較慢。不能只取seed54的.9831宣稱優於LSTM；也不能因平均差小而宣稱等效。最終移除body_acc_x/y，保留body_acc_z、body_gyro_x/y/z、total_acc_x/y/z。FSFC selector成本11.635s，LSTM訓練平均10.984s，FSFC+LSTM訓練平均14.821s（各自CV選出的epochs為6與8，因此時間差不只是通道數效果）。

跨分支參考：B的FPCA+SVM F1=.9550、FSFC+SVM=.9505；C的兩LSTM平均=.9594/.9572。B與C使用相同subject folds，但C增加early stopping並有3-seed報告；Raw SVM .9562仍屬舊holdout結果。這些數字不構成顯著性排行榜。

資料與圖表：[平均結果](results/har/lstm/results.csv)、[逐seed結果](results/har/lstm/results_by_seed.csv)、[CV全表](results/har/lstm/cv_summary.csv)、[最佳設定](results/har/lstm/best_cv.json)、[test逐筆預測](results/har/lstm/test_predictions.csv)、[跨分支比較](results/har/lstm/comparison.csv)、[比較圖](results/har/lstm/method_comparison.png)、[學習曲線](results/har/lstm/learning_curves.png)、[六組confusion matrices](results/har/lstm/confusion_matrices.png)、[驗證](results/har/lstm/verification.json)。

程式：[run_lstm_har.py](run_lstm_har.py)。本分支比較 **LSTM** 與 **FSFC + LSTM (temporal HAR adaptation)**；兩者輸入均為標準化後的 `N × 128 × channels` 時間序列，不把 FPC component 當成時間點。使用 [optimization 的三折受試者分割](results/har/optimization/cv_manifest.csv)，稱為 stage C，延續相同 folds，但另有 neural-network training/early-stopping 設計。

**與原論文的差異：** 正式論文 Section 3 說 r-SVM/r-LSTM 使用所選特徵的 FPC representation；Appendix B 說普通 LSTM 使用曲線取樣值，兩層各50 units、ReLU、softmax、Adam、batch32、200 epochs。先前將 r-LSTM 直接解釋為所選通道原始序列不夠精確。本分支為清楚比較 HAR 的通道縮減，兩組均保留128點真實時間順序，並沿用已安裝的 PyTorch 標準 tanh/sigmoid LSTM；因此是 HAR 調整版，不是原文 r-LSTM 的逐項重現。兩層50 units、兩類 logits、cross-entropy（推論時softmax）、Adam、batch32；沒有dropout。CPU單執行緒與 deterministic algorithms；梯度裁切norm1。

選參數使用 seed54，在三折各自搜尋 learning rate={0.001,0.003}，最多60 epochs，validation macro-F1 連續8 epochs沒有嚴格提升即停止，保留最早的最佳epoch。兩方法使用相同候選與規則；各自按三折平均F1選learning rate，同分取較小值。**最終epochs取該設定三折最佳epochs的中位數**，再用全部官方train固定epochs訓練，不用test early stopping。CV分數同時用於early stopping及選參數，並非nested CV無偏估計。

FSFC selector固定使用前輪standalone FSFC的CV選擇 k=16、alpha=.8、c_lam=.01，並在每折training上重新fit scaling、FPCA及官方兩階段DAL/SOFT。它沒有直接沿用SVM專用的k32，也不根據本輪test挑通道。LSTM接收選中通道的標準化曲線，FPCA僅用於selector。正式重訓後的selector依完整官方train重新估計。

固定設定後，使用 seeds54/55/56 分別訓練與測試，保留全部結果，報告三seed平均與population SD，不挑最高分seed、不做ensemble。這個SD僅反映初始化／batch order的變動，不是受試者抽樣信賴區間。所有神經模型檢查loss/gradient/weight有限值、保存訓練歷程並重載驗證預測；完成early stopping不等同數學上證明收斂。FSFC仍另做原有DAL/KKT收斂檢查。

結果另存 [lstm](results/har/lstm)，smoke另存 [lstm_smoke](results/har/lstm_smoke)。舊formal/extended/optimization檔案以SHA-256保護。時間分開記錄curve scaling/transform、FSFC selector（含其FPCA）、LSTM訓練、test推論。每seed總流程時間包含完整selector成本；實際執行在seeds間快取相同selector與前處理，因此每seed等效時間加總不是實際整批wall time。CV搜尋時間另存，不包含在最終流程時間。

重跑（已有prepared資料與optimization的分割／選擇檔案；會覆寫本分支輸出）：

```bat
conda activate fsfc
cd /d C:\Users\ASUS\funGCN
python run_lstm_har.py --smoke
python run_lstm_har.py
```

本分支仍屬已觀察過test後的探索性延伸；Raw SVM尚未用相同三折協定重跑。

### English report supplement: LSTM comparison

We added a temporal LSTM baseline and an FSFC-selected temporal LSTM using the same three subject-disjoint folds as the expanded FPCA study. Both networks consumed standardized 128-step curves and used two standard PyTorch LSTM layers with 50 hidden units each, followed by a two-class linear head. Unlike the original paper's reduced FPC-input LSTM and ReLU activation, this HAR adaptation preserves the time axis and uses standard tanh LSTM cells. Adam learning rates of 0.001 and 0.003 were evaluated with batch size 32, an epoch cap of 60 and validation macro-F1 early stopping with patience eight. The selector used the previously CV-selected standalone FSFC configuration (k=16, alpha=0.8, c_lam=0.01), refitted separately within each training fold. All transforms and channel selection used training data only.

Both models selected a learning rate of 0.003. Final training used six epochs for LSTM and eight for FSFC + LSTM, obtained from the median best epoch across folds before accessing test outcomes. Across seeds 54, 55 and 56, LSTM achieved test accuracy 0.9596 ± 0.0090 and macro-F1 0.9594 ± 0.0092. FSFC + LSTM achieved accuracy 0.9574 ± 0.0195 and macro-F1 0.9572 ± 0.0195 while retaining seven of nine channels. These standard deviations describe training-seed variability, not population uncertainty. Mean final pipeline time increased from 11.270 s to 26.743 s, including selector cost. The selected-channel model's seed-specific F1 ranged from 0.9360 to 0.9831, so reporting only its best run would be misleading. The small mean performance difference does not establish equivalence, and this extension remains exploratory after earlier test inspection.

## 2026-12-02：提高 FPCA 維度的優化實驗（已執行）

**本節為stage B結果；最新LSTM延伸見上節，後續五方法表格與英文段落保留為更早的實驗紀錄。** 新程式為 [optimize_har.py](optimize_har.py)，輸出獨立存於 [optimization](results/har/optimization)，舊 formal／extended 輸出已用 SHA-256 核對未修改。

將官方 train 的 21 位受試者以 seed=54 分成三組，每折 14 人訓練、7 人驗證。每折獨立估計標準化與官方 FPCA；測試 k∈{8,16,24,32}、SVM C∈{0.1,1,10}、gamma=scale，固定 FSFC alpha=0.8、c_lam=0.01 與官方 SOFT 步驟。以三折 macro-F1 的等權平均選設定；同分優先較小 k，再較小 C。選擇存檔後才以完整官方 train 重訓並評估 test。這次沒有重搜正則化強度，也沒有重跑 LR／Raw SVM。

| 方法 | k / C | CV macro-F1 ± SD | Test accuracy | Test macro-F1 | 通道數 | 最終流程秒數 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| FPCA + SVM | 24 / 10 | 0.9866 ± 0.0160 | 0.9551 | 0.9550 | 9 | 0.503 |
| FSFC | 16 / — | 0.7687 ± 0.0464 | 0.7026 | 0.7006 | 7 | 12.532 |
| FSFC + SVM | 32 / 10 | 0.9833 ± 0.0159 | 0.9506 | 0.9505 | 8 | 20.130 |

SD 為三折分數的 population standard deviation，不是信賴區間。最終流程包含標準化／FPCA fit、train/test transform、模型（含 FSFC selector）訓練、test decision score 與 prediction；不含資料載入、CV、存檔、驗證及繪圖。完整 CV 搜尋共 85.824 秒，FPCA 與 selector 共用快取，不能把各方法時間直接相加。這些都是單次計時。

同一套三折 CV 下，k=8 的最佳 FPCA + SVM / FSFC + SVM 平均 F1 分別為 0.9690 / 0.9550；提高 k 後為 0.9866 / 0.9833，支持擴大表示維度有助這兩條 pipeline 的驗證表現。Standalone FSFC 的 CV 僅由 0.7674 升至 0.7687，test 則由歷史 0.7183 降至 0.7006，因此不能宣稱全面改善。

Hybrid test F1 從前輪 0.9247 提高至 0.9505（+2.59 個百分點），但通道數 7→8、最終時間約 8.031→20.130 秒；前後也同時改了 CV 協定及 C，因此 test 改善不能全部歸因於 k。新 hybrid 比同輪 FPCA + SVM 低 0.45 個百分點，少一通道（11.1%），仍無速度優勢。前輪 Raw SVM F1=0.9562 僅為歷史參考，其選參數採舊單次 holdout，不能標成相同三折協定的比較。

Hybrid 最終僅移除 body_acc_x，保留其餘八通道，k=32 平均保留 91.61% 變異。Standalone FSFC 移除 body_acc_x/y，保留七通道，k=16 保留 76.98%。Hybrid confusion matrix（列為真實、欄為預測；downstairs/upstairs）為 [[405,15],[29,442]]，錯誤 44 筆，前輪為 67 筆。通道選取不等同移除實體感測器。

12 次 CV selector fit 中 11 次通過；第 3 折 k=24 在初始 DAL 達迭代上限未收斂（primal KKT residual≈0.944），已保存 traceback，沒有放寬容忍值或用失敗模型預測。該 k 的 FSFC 與三組 hybrid 候選均不具選取資格；84 筆候選／折紀錄中 80 筆成功、4 筆失敗或依賴失敗。最終兩個 FSFC pipeline 都通過收斂與 primal KKT 檢查。所有已存模型重載後都重現 891 筆 test 預測，且檢查了受試者互斥與 training-only 均值。

這是看過前輪 test 後設計的**探索性優化**；本輪設定只依 CV 選取，但同一 test 的重複使用仍限制確認性結論。不可宣稱顯著優於 baseline 或已證實等效。

主要檔案：[結果表](results/har/optimization/results.csv)、[CV 全表](results/har/optimization/cv_summary.csv)、[最佳設定](results/har/optimization/best_cv.json)、[分割資訊](results/har/optimization/cv_manifest.csv)、[逐筆 test 預測](results/har/optimization/test_predictions.csv)、[診斷與錯誤](results/har/optimization/fold_diagnostics.json)、[版本與來源雜湊](results/har/optimization/environment.json)、[驗證紀錄](results/har/optimization/verification.json)。CV manifest 的 `split` 保留舊分割供追溯，本輪請以 `validation_fold` 欄位為準。

圖表：[k 與 CV／解釋變異](results/har/optimization/cv_components.png)、[選取穩定性](results/har/optimization/channel_stability.png)、[方法比較](results/har/optimization/method_comparison.png)、[confusion matrices](results/har/optimization/confusion_matrices.png)。CV 圖排除未完整成功的 k=24 FSFC／hybrid 點；穩定性圖的 k=24 計數僅有兩個成功 fit，不可解讀失敗為通道被拒絕。

在既有 Anaconda Prompt 重跑（沿用已準備資料；會覆寫 optimization 輸出）：

```bat
conda activate fsfc
cd /d C:\Users\ASUS\funGCN
python optimize_har.py --smoke
python optimize_har.py
```

### English report supplement: exploratory optimization

We investigated whether the original eight-component representation restricted predictive performance. Using only the official training set, we constructed three subject-disjoint folds (14 training and seven validation participants per fold; seed 54). Pointwise standardization and channel-specific FPCA were fitted separately within each fold. We evaluated 8, 16, 24 and 32 components per channel, with SVM C in {0.1, 1, 10} and gamma=scale. FSFC regularization remained fixed at alpha=0.8 and c_lam=0.01, including the official SOFT adaptation. Configurations were selected by mean validation macro-F1 across all three folds before refitting on the complete official training set.

The selected FPCA + SVM (k=24, C=10) achieved test accuracy 0.9551 and macro-F1 0.9550 with nine channels. FSFC + SVM (k=32, C=10) achieved accuracy 0.9506 and macro-F1 0.9505 with eight channels, compared with the previous hybrid macro-F1 of 0.9247 using seven channels. Standalone FSFC (k=16) achieved macro-F1 0.7006 and did not improve. The hybrid retained 91.61% of standardized channel variance on average, but required 20.130 seconds for final preprocessing, fitting and prediction, compared with 0.503 seconds for FPCA + SVM. Thus, improved hybrid prediction came with weaker channel reduction and greater computational cost. One k=24 FSFC fold failed convergence checks; configurations requiring that selector were excluded. All final models passed convergence checks where applicable and reproduced their saved predictions. Because this optimization followed inspection of earlier test results, it is exploratory; neither statistical superiority nor equivalence is claimed. Changes in k, C and validation protocol prevent attributing historical test gains solely to FPCA rank.

## 前一輪實驗紀錄

本實驗依據 Boschi et al. 的 **A New Computationally Efficient Algorithm to solve Feature Selection for Functional Data Classification in High-dimensional Spaces**，ICML 2024，PMLR 235:4383–4402。使用官方 IBM/funGCN 的 FPCA 與 DAL 核心，將九通道 HAR 曲線用於上樓／下樓分類。這是新資料集上的應用實驗，不是論文高維模擬結果的重現。

最新五方法結果：未壓縮 Raw SVM 的 macro-F1 為 **0.9562**，FPCA + SVM 為 **0.9404**，FSFC + SVM 為 **0.9247**。FSFC 選出 7／9 通道；相較 FPCA + SVM，macro-F1 下降 1.58 個百分點；相較 Raw SVM 則下降 3.15 個百分點。本次沒有證據支持 FSFC 提高準確率或端到端訓練速度。

## 新增未壓縮 SVM 的延伸實驗

這是第一輪 test 結果已觀察後新增的探索性 baseline，並非事前完全固定的確認性實驗。Raw 指「不做 FPCA 或通道選取」：仍使用官方已濾波切窗的訊號，並以 training 統計做逐通道逐時間點標準化，再將 `9 × 128` 攤平成 1,152 維。沿用原本 seed=54 的受試者分割。標準化公式與 FPCA pipeline 相同，但沒有基底投影。

搜尋 C ∈ {0.1,1,10}、gamma ∈ {scale,0.01,0.1}，與既有 SVM 的搜尋值一致；九組皆收斂、無警告。以 validation macro-F1 選出 C=10、gamma=scale，validation macro-F1=1.0000。設定存檔後才用完整官方 train 重訓並評估 test；沒有根據這次 test 結果再調整設定。`gamma=scale` 會依表示的維度和變異計算數值，Raw SVM 最終為約 0.00086806，不能理解為三種 SVM 使用相同數值 gamma。

| Method | Input dimensions | Channels | Test accuracy | Test macro-F1 | Final seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw SVM | 1152 | 9 | 0.9562 | 0.9562 | 1.639 |
| Logistic Regression on FPCA | 72 | 9 | 0.7284 | 0.7275 | 0.406 |
| FPCA + SVM | 72 | 9 | 0.9405 | 0.9404 | 0.454 |
| FSFC | 56 | 7 | 0.7183 | 0.7183 | 7.940 |
| FSFC + SVM | 56 | 7 | 0.9248 | 0.9247 | 8.031 |

Raw SVM 比 FPCA + SVM 的 macro-F1 高約 1.58 個百分點，但流程較慢；FSFC + SVM 比 Raw SVM 低約 3.15 個百分點，且整體流程較慢。Raw SVM 錯 39 筆、FPCA + SVM 錯 53 筆、hybrid 錯 67 筆。這些是不同 pipeline 各自選參數後的比較，不能將差異全部視為純粹移除 FPCA 或純粹移除通道的因果效果。

Raw SVM 最終時間拆分：前處理 0.103 s、fit 0.808 s、decision score 與 prediction 0.728 s，總計 1.639 s；搜尋另計 9.113 s。其餘四方法沿用第一輪實測時間，沒有為這次比較重跑，因此是同環境不同執行批次的單次 wall-time 觀察，不是嚴格的多次計時 benchmark。Raw SVM 也包含 decision score 與 label prediction，與原流程的計時範圍一致。

原本四方法結果完整保留在 [formal](results/har/formal)，其中舊名稱 `SVM` 指 **FPCA + SVM**。五方法彙整在 [extended](results/har/extended)：[結果表](results/har/extended/results.csv)、[比較圖](results/har/extended/method_comparison.png)、[五方法混淆矩陣](results/har/extended/confusion_matrices.png)、[Raw SVM 調參紀錄](results/har/extended/raw_svm_validation_trials.json)、[模型與統計驗證](results/har/extended/raw_svm_verification.json)。舊模型、參數與預測仍以 formal 為原始來源；extended 另存新模型與彙整結果。原始結果檔案已用 SHA-256 確認未被修改。

新增腳本：[run_raw_svm.py](run_raw_svm.py)。已有第一輪結果時只需：

```bat
conda activate fsfc
python run_raw_svm.py --smoke
python run_raw_svm.py
python plot_results.py --results results/har/extended
```

相較原論文，新增 Raw SVM 在「直接使用曲線取樣值」這點更接近 Appendix B 的 baseline；仍使用本專案 HAR、sklearn、受試者 holdout 與 validation 調參，並非原文 kernlab 預設設定的逐項重現。

## 重跑方式

在原本的 Anaconda Prompt 執行：

```bat
conda activate fsfc
cd /d C:\Users\ASUS\funGCN
python prepare_har.py
python run_har.py --smoke
python run_har.py
python plot_results.py
python run_raw_svm.py --smoke
python run_raw_svm.py
python plot_results.py --results results/har/extended
```

所有資料／輸出路徑皆相對於 repository 根目錄。既有資料位於 `data/UCI HAR Dataset`，不用重新下載。先完成第一輪四方法，再新增 Raw SVM 與五方法繪圖。重跑會更新同名輸出；需要比較不同實驗時，可將相同的 `--output results/har_second` 傳給 prepare_har、run_har、run_raw_svm，再用 `plot_results.py --results results/har_second/extended` 繪圖。以下未特別註明的 formal 紀錄與統計描述第一輪實驗。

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

## 第一輪四方法結果與時間定義

| Method | Test accuracy | Test macro-F1 | Channels | Final pipeline seconds | Search seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.7284 | 0.7275 | 9 | 0.406 | 0.758 |
| FPCA + SVM (原檔名稱 SVM) | 0.9405 | 0.9404 | 9 | 0.454 | 3.599 |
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

Initially, we compared logistic regression and an RBF SVM on all-channel FPCA scores, standalone FSFC, and an RBF SVM restricted to FSFC-selected channels. Hyperparameters were selected by validation macro-F1 over a prespecified small grid. The complete adaptive FSFC pipeline was evaluated for each candidate; the hybrid pipeline jointly selected its FSFC and SVM settings. After fixing the settings, we refitted preprocessing and all model stages on the combined training and validation partitions and evaluated the official test set. We excluded degenerate adaptive candidates and verified solver convergence with both the official criterion and an independent primal group KKT check. Runtime measurements include final preprocessing, fitting and prediction, with hyperparameter search reported separately.

As an exploratory extension after observing the initial test results, we added an RBF SVM on standardized sampled curves without FPCA (1,152 dimensions). It used the same subject split and C/gamma search values as the existing SVM. Validation selected C=10 and gamma=scale before final refitting and test evaluation. This baseline more closely follows the paper's use of sampled curves, while retaining our HAR evaluation protocol. The previous models and predictions were retained unchanged.

### Results and discussion

The uncompressed SVM achieved the highest observed test accuracy (0.9562) and macro-F1 (0.9562), followed by FPCA + SVM (accuracy 0.9405; macro-F1 0.9404). FSFC selected seven of nine channels, and FSFC + SVM achieved accuracy 0.9248 and macro-F1 0.9247. This represents a 22.2% channel reduction with a 1.58 percentage-point macro-F1 decrease relative to FPCA + SVM and a 3.15 percentage-point decrease relative to uncompressed SVM. Standalone FSFC achieved macro-F1 0.7183 versus 0.7275 for logistic regression. Final pipeline wall times were 1.639 s for uncompressed SVM, 0.454 s for FPCA + SVM, 0.406 s for logistic regression, 7.940 s for FSFC and 8.031 s for FSFC + SVM. The new baseline was timed in a later run; these are single-run measurements rather than repeated benchmark estimates. FPCA reduced the observed SVM pipeline time at a performance cost, whereas the FSFC hybrid did not improve predictive performance or total runtime over either SVM baseline.

These findings concern a low-dimensional problem with only nine functional variables, unlike the high-dimensional settings motivating FSFC. The strong RBF SVM results relative to both linear models suggest that nonlinear relationships may be useful, although this experiment does not isolate the mechanism. All FPCA-based selected configurations used eight components per channel, the upper boundary of the grid; these explained an average of 63.54% of standardized channel variation on the final training set. The restricted representation grid may limit performance. Channel membership changed after refitting despite the count remaining seven. A single validation partition, nine test participants, and correlated overlapping windows limit claims about stability and statistical equivalence. No significance or noninferiority claim is made. The additional baseline is exploratory; its hyperparameters were chosen using validation, not by selecting among test outcomes.

### Reference

Boschi, T., Bonin, F., Ordonez-Hurtado, R., Pascale, A., & Epperlein, J. P. (2024). A New Computationally Efficient Algorithm to solve Feature Selection for Functional Data Classification in High-dimensional Spaces. *Proceedings of the 41st International Conference on Machine Learning*, PMLR, 235, 4383–4402. https://proceedings.mlr.press/v235/boschi24a.html
