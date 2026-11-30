# Báo cáo Thực nghiệm Trụ 1 — Bộ dữ liệu IKEA ASM (`Lack_TV_Bench`)

---

## 1. Thiết lập dữ liệu & giao thức thực nghiệm

* **Nguồn dữ liệu:** Bộ **IKEA ASM** chính thức (gói `Data - RGB top view` camera **`dev3`** + `action_annotations.zip` gồm `ikea_annotation_db_full`, `gt_action.npy`, `gt_segments.json`). Góc camera `dev3` đã được đối chiếu trực quan khớp 100% với video demo của `RAVEE_org` (`demo_midframe.png` vs `check_0007_midframe.png`).
* **Quy tắc chọn tập mẫu 20 video (tái lập):** Từ **91** lượt lắp `Lack_TV_Bench` hợp lệ có đủ nhãn hành động và video `dev3`:
  1. Cố định `0007_black_table_02_01_2019_08_16_13_21` (video chuẩn cho Bài 2 Robustness).
  2. Chọn ngẫu nhiên cố định 19 video còn lại bằng `random.Random(42).sample(sorted(remaining_90), 19)`.
* **Chuẩn hóa 25 → 15.0 FPS & đồng bộ `True_Log`:**
  * Toàn bộ 20 video gốc đều `1920×1080 @ 25.0 FPS`, tổng `60,766` frame, khớp tuyệt đối **0 sai lệch** giữa OpenCV actual frames, `ikea_annotation_db_full.nframes`, `gt_action.npy` và `gt_segments.json`.
  * Resample chính xác về **15.0 FPS** theo công thức `src_idx(t) = round(t * 25 / 15)` (`36,465` frame, sai số thời gian tối đa ±13.3 ms, bảo toàn tuyệt đối ranh giới từng giây; tránh bug giảm FPS `ggT(fps, fps-15)` trong `RAVEE_org/toolbox/preprocessing.py`).
  * Gom `True_Log` 1 giây/dòng (`second = frame_idx_15fps // 15`, majority vote, hòa chọn nhãn xuất hiện trước) → tổng **`2,440` giây**, **13 nhãn duy nhất** (12 hành động + `"NA"`), **`K_second_level == K_frame_level`** (`6–10`) trên 20/20 video.
* **Cấu hình đối chứng (tuần tự tuyệt đối, Cold Run 4 chặng):**
  * **`M0` (`RAVEE_org`):** Venv Python `3.10.11` / OpenCV `4.11.0`, Docker `idt-orig:latest`, giữ nguyên mã nguồn gốc không cố định seed, `req_clust = K_second_level`.
  * **`E2` (`RAVEE_optz`):** Venv Python `3.14.0` / OpenCV `5.0.0`, Docker `ravee-idt:cuda`, `backend="cuda"`, `workers=6`, FV `mode="optimized"`, `random_state=0` (và `0..4` / `0..9` cho kiểm định đa seed & độ ổn định), `fit_samples=100000`, `gmm_tol=0.003`, `workers=6`, `posterior="numpy"`, `OMP/OPENBLAS/MKL_NUM_THREADS=1`, `req_clust = K_second_level`.

---

## 2. Hiệu năng Cold Run 20 video (`M0` vs `E2`) & Tài nguyên đỉnh

### 2.1. Tổng thời gian 20 video và hệ số tăng tốc

| Công đoạn | Tổng `M0` (s) | Tổng `E2` (s) | Tăng tốc tổng (`M0 / E2`) | Tăng tốc từng video (`mean ± SD`, `min–max`) |
| --- | :-: | :-: | :-: | :-: |
| `Preprocessing` | 223.79 | 207.75 | **1.08×** | `1.08 ± 0.12×` (`0.97–1.48×`) |
| `IDT (Docker)` | 10,546.62 *(175.8 ph)* | 3,080.51 *(51.3 ph)* | **3.42×** | `3.45 ± 0.36×` (`2.92–4.07×`) |
| `Fisher Vector` | 1,278.87 *(21.3 ph)* | 554.78 *(9.2 ph)* | **2.31×** | `2.41 ± 0.56×` (`1.80–4.27×`) |
| `TW-FINCH` | 3.14 | 2.60 | **1.21×** | `1.26 ± 0.71×` (`0.71–4.16×`) |
| **Total (20 video)** | **12,052.42 s** *(200.87 ph)* | **3,845.64 s** *(64.09 ph)* | **3.13×** | **`3.14 ± 0.28×`** (`2.79–3.73×`) |

### 2.2. Tài nguyên đỉnh toàn đợt 20 video

| Tài nguyên | `M0` | `E2` | Ghi chú |
| --- | :-: | :-: | --- |
| **Max Peak RAM Docker (cgroup)** | **1.99 GiB** | **3.45 GiB** | Dưới xa trần 6 GiB container |
| **Max Peak RAM Fisher Vector (RSS)** | **1.20 GiB** | **0.55 GiB** | `E2` giảm **54.0%** RAM đỉnh host |
| **Max Peak VRAM GPU (GTX 1650)** | N/A | **2,122 MiB** (`51.81%` / 4,096 MiB) | Ổn định `2,108–2,122 MiB` suốt 20 video |
| **Max GPU Temp** | N/A | **56 °C** | `52–56 °C` suốt 20 video, không tụt xung nhiệt |
| **Đồng bộ khung & giây** | `36,443` dòng FV / `2,440` s | `36,443` dòng FV / `2,440` s | **`0` giây `Unassigned (-1)`** trên cả 2 hệ thống |

---

## 3. Chất lượng phân cụm — Kiểm định Đa seed (5 lượt × 20 video = 100 bản ghi/hệ thống)

### 3.1. Gộp toàn bộ `2,440` giây (Pooled — chuẩn Table 4c)

| Chỉ số (Pooled 2,440 s) | `M0` (`mean ± SD`, `min–max`) | `E2` (`mean ± SD`, `min–max`) | Δ (`E2 − M0`) | Bài báo gốc *(Table 4c)* |
| --- | :-: | :-: | :-: | :-: |
| **Oracle RI** | `0.7508 ± 0.0164` (`0.7256–0.7682`) | **`0.7671 ± 0.0158`** (`0.7463–0.7826`) | **+0.0162** | *0.8777* |
| **Oracle ARI** | `0.4847 ± 0.0257` (`0.4449–0.5128`) | **`0.5092 ± 0.0256`** (`0.4783–0.5363`) | **+0.0245** | *0.7193* |
| **Oracle Accuracy** | `0.6747 ± 0.0058` (`0.6680–0.6803`) | **`0.6822 ± 0.0070`** (`0.6758–0.6930`) | **+0.0075** *(+0.75 pp)* | *0.7722* |
| **Weighted Precision** | `0.6439 ± 0.0130` (`0.6284–0.6602`) | **`0.6466 ± 0.0175`** (`0.6206–0.6680`) | **+0.0027** *(+0.27 pp)* | *0.7537* |
| **Weighted Recall** | `0.6747 ± 0.0058` (`0.6680–0.6803`) | **`0.6822 ± 0.0070`** (`0.6758–0.6930`) | **+0.0075** *(+0.75 pp)* | *0.7722* |

> **Giải thích khoảng cách so với mốc Table 4c bài báo gốc (`Acc 77.22%`, `ARI 0.7193`):** Bài báo gốc để chuyên gia **xem từng phân đoạn liên tiếp và gán nhãn thủ công theo ngữ cảnh từng đoạn** (cho phép 2 đoạn khác nhau thuộc cùng 1 cụm ID mang nhãn khác nhau), trong khi đánh giá tự động ở đây áp dụng **Oracle mapping theo cụm ID** (mỗi cụm ID chỉ được gán duy nhất 1 nhãn GT chiếm đa số trên toàn video — khắc khe hơn nhiều vì chặn việc tách nhãn ở các đoạn lặp lại của cùng cụm) đồng thời dùng tập mẫu ngẫu nhiên 20 video (`seed=42`) trong 91 video `Lack_TV_Bench`. Quan trọng hơn, trên cùng giao thức chuẩn hóa, **`E2` vượt `M0` ở cả 5/5 chỉ số Pooled lẫn 5/5 chỉ số trung bình theo video**.

### 3.2. Trung bình theo từng video (20 video × 5 lượt)

| Chỉ số (Mean 20 video) | `M0` (`mean ± SD`, `min–max`) | `E2` (`mean ± SD`, `min–max`) | Δ (`E2 − M0`) |
| --- | :-: | :-: | :-: |
| **Raw RI** *(không nhìn GT)* | `0.6641 ± 0.0046` (`0.6563–0.6679`) | **`0.6850 ± 0.0080`** (`0.6750–0.6954`) | **+0.0209** |
| **Raw ARI** *(không nhìn GT)* | `0.1594 ± 0.0063` (`0.1492–0.1649`) | **`0.2125 ± 0.0160`** (`0.1900–0.2297`) | **+0.0531** |
| **Oracle RI** | `0.7142 ± 0.0173` (`0.6963–0.7370`) | **`0.7343 ± 0.0208`** (`0.7059–0.7558`) | **+0.0201** |
| **Oracle ARI** | `0.4293 ± 0.0266` (`0.4033–0.4647`) | **`0.4583 ± 0.0286`** (`0.4192–0.4874`) | **+0.0290** |
| **Oracle Accuracy** | `0.6753 ± 0.0052` (`0.6701–0.6830`) | **`0.6816 ± 0.0069`** (`0.6752–0.6921`) | **+0.0063** *(+0.63 pp)* |

### 3.3. Precision / Recall theo từng nhãn (13 lớp — 5 lượt `mean ± SD`)

| Nhãn hoạt động | Support (s) | `M0` Precision | `E2` Precision | `M0` Recall | `E2` Recall |
| --- | :-: | :-: | :-: | :-: | :-: |
| `spin leg` | 1,278 | `0.7673 ± 0.0142` | **`0.7838 ± 0.0183`** | **`0.9416 ± 0.0073`** | `0.9343 ± 0.0100` |
| `NA` | 354 | `0.4534 ± 0.0345` | **`0.4777 ± 0.0305`** | `0.4757 ± 0.0599` | **`0.5147 ± 0.0511`** |
| `attach shelf to table` | 258 | `0.6450 ± 0.0778` | **`0.6819 ± 0.0500`** | `0.7194 ± 0.0815` | **`0.7217 ± 0.0348`** |
| `pick up leg` | 123 | `0.3537 ± 0.0293` | **`0.3624 ± 0.0914`** | `0.1789 ± 0.0868` | `0.1675 ± 0.0621` |
| `flip table` | 118 | `0.4504 ± 0.1226` | `0.3858 ± 0.0388` | `0.1746 ± 0.0653` | **`0.2610 ± 0.0676`** |
| `align leg screw with table thread` | 113 | **`0.7654 ± 0.0709`** | `0.6747 ± 0.1575` | `0.0956 ± 0.0115` | **`0.1451 ± 0.0827`** |
| `tighten leg` | 77 | `0.5486 ± 0.1890` | `0.5012 ± 0.1991` | `0.3481 ± 0.1479` | `0.2519 ± 0.1404` |
| `pick up shelf` | 61 | `0.4429 ± 0.4415` | `0.1567 ± 0.2538` | `0.0393 ± 0.0377` | `0.0426 ± 0.0587` |
| `rotate table` | 25 | `0.2941 ± 0.3385` | `0.3444 ± 0.3561` | `0.1520 ± 0.1397` | `0.1440 ± 0.1802` |
| `flip table top` | 17 | `0.0909 ± 0.2033` | **`0.3097 ± 0.0279`** | `0.0588 ± 0.1315` | **`0.3765 ± 0.1695`** |
| `lay down table top` | 7 | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` |
| `other` | 6 | `0.3600 ± 0.4980` | `0.4200 ± 0.4025` | `0.2333 ± 0.3249` | `0.4000 ± 0.3651` |
| `pick up table top` | 3 | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` |

---

## 4. Phân tích kỹ thuật ca `zero_fallback_frames` (`0033` / `0034`) & Hiện tượng `FINCH.update_adj`

* **Hiện tượng:** Trên 20 video, tổng số trajectory của `E2` chỉ giảm nhẹ **−2.76%** (`1,346,576` vs `1,384,794` của `M0`), nhưng số frame kích hoạt fallback `np.zeros((64, 64))` (`<= 63` trajectory/frame) tăng từ `1,562` frame (`4.29%`, 15/20 video) ở `M0` lên `3,908` frame (`10.72%`, 16/20 video) ở `E2` — nặng nhất ở `0034_white_floor_06_03` (`992` vs `80`) và `0033_black_floor_06_03` (`873` vs `38`).
* **Chẩn đoán loại trừ:**
  * **Loại trừ hoàn toàn lỗi rớt chunk `W=6`:** Trên **20/20 video**, số frame trống (`count == 0`, trừ frame 0) bằng **`0`** ở cả `M0` và `E2`; cả 6 chunk đều hoàn tất sạch (`E2/M0 = 0.771–0.944`).
  * **Loại trừ khác biệt ngưỡng ở FV:** Ngưỡng `<= 63` trong `RAVEE_org/toolbox/feature_extraction.py` và `RAVEE_optz/toolbox/feature_extraction.py` giống nhau 100%; các dòng fallback trong `frame_fv.txt` khớp 1-1 với tập `count <= 63` (`max_pairwise_diff = 0.0`).
* **Nguyên nhân gốc (lõi CUDA Farneback):** `RAVEE_optz/IDT/cuda/FarnebackCuda.h` gọi `cv::cuda::FarnebackOpticalFlow::create(0, 0.5, true, 11, 2, ...)` dùng **`winsize = 11`** (làm mượt Gaussian rộng hơn `winsize = 10` của CPU) và tính **FP32** thay vì `double` của `OpticalFlow.h`. Trên các cảnh sàn quay xa ít texture (`06_03`: `0033`, `0034`), khi người lắp ngồi yên xoay cổ tay (`spin leg`), trường flow mượt hơn nhẹ làm nhiều quỹ đạo biên độ `~1.0–1.7 px` rơi xuống dưới ngưỡng lọc tĩnh cứng của `DenseTrackStab` (`IsCameraMotion: disp_max <= 1.0`, `IsValid: min_var = sqrt(3)`). Vì ngay cả `M0` ở các đoạn này đã sát ngưỡng (`median 77–88`), chỉ giảm ~11–12% tổng track khiến trung vị tụt xuống `~37–47`, cắt qua ranh giới cứng `<= 63` của local PCA 64 chiều.
* **Ghi nhận phụ ở `FINCH`:** Trong 2/100 lượt chạy đa seed của `E2` (`run 3` `0008_black_floor`: `6/7` cụm; `run 4` `0009_white_floor`: `8/9` cụm; `M0`: `0/100`), hàm `FINCH.update_adj` gặp hai cặp cụm hòa khoảng cách cực tiểu (chủ yếu do các frame fallback mang vector hằng giống hệt nhau) nên gộp 2 cặp trong 1 bước lặp cố định của `req_numclust`.
* **Hướng khắc phục / giảm thiểu khuyến nghị cho phát triển tiếp theo:**
  1. Dùng **`E1` (CPU `W=6`)** cho các cảnh quay xa / sàn ít texture có mật độ trajectory thấp.
  2. Trong thiết kế thuật toán tương lai: thay local PCA 64 chiều theo từng frame (vướng ngưỡng cứng `<= 63`) bằng chiếu qua **Global PCA** đã fit toàn video.
  3. Thử nghiệm **`winsize = 9`** (hoặc tinh chỉnh `sigma`) ở CUDA Farneback để bám sát biên độ chuyển động nhỏ của CPU `winsize = 10`.

---

## 5. Kiểm định độ ổn định (Bài 2 — Robustness 10 lượt trên `0007`, `K = 7`, 94 giây)

### 5.1. Tương đồng 45 cặp (`raw_cluster` 94 giây) đối chiếu Mục 5.2.3 bài báo

| Thước đo (45 cặp, `0 ≤ i < j ≤ 9`) | `M0` (10 lượt ngẫu nhiên) | `E2` (10 seed `0..9`) | Δ (`E2 − M0`) | Bài báo gốc *(Sec. 5.2.3)* |
| --- | :-: | :-: | :-: | :-: |
| **Pairwise ARI** *(mean ± SD, min–max)* | `0.5782 ± 0.1265` (`0.3405–0.9019`) | `0.5598 ± 0.1423` (`0.2800–0.8905`) | −0.0184 | *0.8196 ± 0.0617* |
| **Pairwise Jaccard** *(pair-counting)* | `0.4872 ± 0.1223` (`0.2904–0.8488`) | **`0.4883 ± 0.1207`** (`0.2635–0.8318`) | **+0.0011** | *0.6231 ± 0.1562* |
| *Pairwise Rand Index* | `0.8850 ± 0.0359` | `0.8568 ± 0.0562` | −0.0282 | — |
| *Hungarian Micro Jaccard* | `0.5786 ± 0.1280` | `0.5713 ± 0.1215` | −0.0073 | — |

* **Điểm mấu chốt về tính tái lập:** Khi thay đổi 10 seed khác nhau, độ ổn định phân cụm thô của `E2` tương đương `M0` (`Pairwise Jaccard` hầu như trùng khớp `+0.0011`, `Pairwise ARI` chỉ lệch `−0.0184`). Khi khóa `RAVEE_FV_SEED=0`, `E2` đạt **tính tất định tuyệt đối (`1.0000`)**, khắc phục hoàn toàn tính không tái lập của `M0`.

### 5.2. Chất lượng 10 lượt trên riêng `0007` so với `True_Log`

| Chỉ số (10 lượt, `0` Unassigned, `7/7` cụm) | `M0` (`mean ± SD`, `min–max`) | `E2` (`mean ± SD`, `min–max`) | Δ (`E2 − M0`) |
| --- | :-: | :-: | :-: |
| **Raw RI** | `0.6318 ± 0.0196` (`0.6065–0.6639`) | `0.6015 ± 0.0402` (`0.5209–0.6527`) | −0.0304 |
| **Raw ARI** | `0.1231 ± 0.0442` (`0.0678–0.1926`) | `0.0715 ± 0.0723` (`−0.0650–0.1696`) | −0.0516 |
| **Oracle RI** | `0.7855 ± 0.0917` (`0.6063–0.8758`) | `0.6803 ± 0.1244` (`0.5369–0.8451`) | −0.1051 |
| **Oracle ARI** | `0.5778 ± 0.1508` (`0.2960–0.7405`) | `0.4090 ± 0.1919` (`0.1907–0.6740`) | −0.1688 |
| **Oracle Accuracy** | `0.7149 ± 0.0255` (`0.6809–0.7553`) | `0.6904 ± 0.0267` (`0.6489–0.7234`) | −0.0245 |

---

## 6. Danh mục file bằng chứng (Artifact Index)

* Tập dữ liệu chuẩn hóa: `datasets/ikea_asm_tv_bench/manifest_20.json`, `videos_15fps/` (20 video 15 FPS), `true_logs/` (20 CSV), `annotations/`, `check_0007_midframe.png`
* Bài 1 (Cold Run 20 video): `experiments/ikea_asm/summary/{ikea_performance_summary.csv,ikea_performance_per_video.csv,ikea_quality_summary.json,ikea_quality_per_video.csv,ikea_per_class_metrics.csv}`, `experiments/ikea_asm/results/{m0,e2}/*.json`, `experiments/ikea_asm/artifacts/{m0,e2}/<scan>/{aligned_seconds.csv,prediction_seconds.csv,segments.csv,profile.json,profile.csv,container.log}`
* Kiểm định Đa seed (5 lượt × 20 video): `experiments/ikea_asm/multiseed_5/summary/{multiseed_summary.json,multiseed_per_run.csv,multiseed_per_class.csv}`
* Bài 2 Robustness (10 lượt trên `0007`): `experiments/ikea_asm/robustness_0007/summary/{robustness_summary.json,pairwise_45_pairs.csv,runs_10_detail.csv}`
* Script thực nghiệm: `experiments/ikea_asm/run_ikea_benchmark.py`, `experiments/ikea_asm/evaluate_ikea.py`, `experiments/ikea_asm/multiseed_5/run_multiseed.py`, `experiments/ikea_asm/robustness_0007/run_robustness.py`
