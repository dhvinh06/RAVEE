# Báo cáo Thực nghiệm Trụ 1 — Bộ dữ liệu Solve4X

> **Trạng thái nghiệm thu Phase 4 Cold Run:** `PASS` (6/6 tiêu chí đạt: đủ 4 công đoạn, điều kiện nguồn AC High Performance, nghỉ nhiệt 180 s giữa E2 và E1, tài nguyên trong ngưỡng, tăng tốc CUDA ≥ 3×, tái lập SHA-256 `seed=0` khớp tuyệt đối).

---

## 1. Thiết lập thực nghiệm

* **Dữ liệu đầu vào:** 2 cảnh lắp ráp **Solve4X** (camera 2, chuẩn hóa về **15.0 FPS**):
  * `scene01_cam2_15fps.mp4`: `5,883` frame (`393` giây đánh giá, `K = 8` cụm)
  * `scene02_cam2_15fps.mp4`: `3,311` frame (`221` giây đánh giá, `K = 8` cụm)
  * **Tổng:** `9,194` frame / **`614` giây**.
* **Phần cứng & môi trường:**
  * CPU: Intel Core i5-11400H (`12` luồng logic), Windows 10 (AC = 1, High Performance).
  * GPU: NVIDIA GeForce GTX 1650 (`4,096 MiB` VRAM, driver `617.14`).
  * Python `3.14.0`, OpenCV `5.0.0`, NumPy `2.5.4`, scikit-learn `1.9.1` (`RAVEE_optz/.venv`); `RAVEE_org/.venv` cho `M0`.
* **Các cấu hình đối chứng:**
  * **`M0` (`RAVEE_org`):** Bản gốc tác giả (Docker `idt-orig:latest`, 1 worker CPU, FV legacy).
  * **`M1` (`RAVEE_optz` legacy):** Bản cơ sở tối ưu giai đoạn đầu (CPU `W=1`, FV tối ưu bước đầu).
  * **`E1` (`RAVEE_optz` CPU `W=6` + FV opt):** Docker CPU `ravee-idt:2116098cbcd0f20e5695`, `workers=6`, FV `mode="optimized"`, `random_state=0`, `fit_samples=100000`, `gmm_tol=0.003`, `workers=6`, `posterior="numpy"`, `OMP/OPENBLAS/MKL_NUM_THREADS=1`.
  * **`E2` (`RAVEE_optz` CUDA `W=6` + FV opt):** Docker GPU `ravee-idt:cuda` (`--gpus all`, `--memory=6g`), `backend="cuda"`, `workers=6`, cùng cấu hình FV tối ưu như `E1`.

---

## 2. Hiệu năng Cold Run theo từng công đoạn (`scene01` + `scene02`)

### 2.1. Tổng thời gian 2 cảnh (gộp `614` giây) và hệ số tăng tốc

| Công đoạn | `M0` (s) | `M1` (s) | `E1` CPU W=6 (s) | `E2` CUDA W=6 (s) | Tăng tốc `E1 / M0` | Tăng tốc `E2 / M0` | Tăng tốc `E2 / E1` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Preprocessing` | 42.64 | 45.26 | 32.63 | 33.75 | 1.31× | 1.26× | 0.97× |
| `IDT (Docker)` | 2,926.98 | 2,468.48 | 1,048.86 | **716.40** | **2.79×** | **4.09×** | **1.46×** |
| `Fisher Vector` | 409.12 | 275.55 | **101.90** | 106.00 | **4.01×** | **3.86×** | 0.96× |
| `TW-FINCH` | 1.57 | 1.46 | 1.54 | 1.66 | 1.02× | 0.94× | 0.93× |
| **Total (4 chặng)** | **3,380.31 s** *(56.34 ph)* | **2,790.74 s** *(46.51 ph)* | **1,184.94 s** *(19.75 ph)* | **857.81 s** *(14.30 ph)* | **2.85×** | **3.94×** | **1.38×** |

### 2.2. Chi tiết theo từng cảnh (`scene01` vs `scene02`)

| Cấu hình | `scene01` Pre / IDT / FV / FINCH (s) | `scene01` Total (s) | `scene02` Pre / IDT / FV / FINCH (s) | `scene02` Total (s) | Speedup vs `M0` |
| --- | :-: | :-: | :-: | :-: | :-: |
| `M0` | 29.65 / 2,031.93 / 272.02 / 1.20 | 2,334.80 | 13.00 / 895.05 / 137.09 / 0.37 | 1,045.51 | 1.00× |
| `M1` | 33.38 / 1,605.55 / 180.27 / 1.13 | 1,820.33 | 11.88 / 862.93 / 95.28 / 0.33 | 970.41 | 1.21× |
| `E1` | 20.05 / 673.07 / 56.48 / 1.11 | 750.71 | 12.58 / 375.79 / 45.42 / 0.44 | 434.22 | **2.85×** |
| `E2` | 21.44 / 465.28 / 59.20 / 1.31 | **547.23** | 12.32 / 251.12 / 46.80 / 0.35 | **310.58** | **3.94×** |

---

## 3. Tài nguyên đỉnh

| Tài nguyên | `M1` | `E1` (CPU W=6) | `E2` (CUDA W=6) | Ngưỡng chấp nhận |
| --- | :-: | :-: | :-: | :-: |
| **Peak RAM Docker (cgroup)** | — | **4.68 GiB** *(s01: 4.68, s02: 2.48)* | **5.65 GiB** *(s01: 5.65, s02: 3.50)* | `< 6.5 GiB` (đạt) |
| **Peak RAM Fisher Vector (RSS)** | 2.80 GiB | **1.69 GiB** *(s01: 1.69, s02: 0.77)* | **1.63 GiB** *(s01: 1.63, s02: 0.74)* | `< 2.5 GiB` (đạt) |
| **Peak VRAM GPU (GTX 1650)** | N/A | N/A | **2.07 GiB** *(~2,124 MiB / 4,096 MiB = 51.9%)* | `< 3.5 GiB` (đạt) |
| **Peak GPU Temp** | N/A | N/A | **51 °C** *(cả s01 và s02; 1,522 mẫu @ 0.5 s)* | Rất mát, 0 lỗi mẫu |

---

## 4. Chất lượng phân cụm (Combined 614 giây & Kiểm định 10 seed Phase 3)

| Cấu hình | Chế độ đo | Raw ARI | Oracle ARI | Oracle Accuracy | Giây đúng / 614 |
| --- | --- | :-: | :-: | :-: | :-: |
| `M0` (`RAVEE_org`) | Đơn lượt baseline | 0.2278 | 0.4876 | 70.36% | 432 |
| `M1` (`RAVEE_optz` legacy) | Đơn lượt baseline | 0.2114 | 0.4807 | 68.73% | 422 |
| **`E1` (CPU W=6 + FV opt)** | `seed = 0` (Phase 4 Cold) | 0.2109 | 0.5790 | 75.24% | 462 |
| **`E1` (CPU W=6 + FV opt)** | **10 seed Phase 3 (`mean ± SD`)** | **`0.2084 ± 0.0204`** | **`0.4912 ± 0.0603`** | **`70.67 ± 4.02%`** | `433.9 ± 24.7` |
| **`E2` (CUDA W=6 + FV opt)** | `seed = 0` (Phase 4 Cold) | 0.1983 | 0.4595 | 66.29% | 407 |
| **`E2` (CUDA W=6 + FV opt)** | **10 seed Phase 3 (`mean ± SD`)** | **`0.2039 ± 0.0268`** | **`0.4785 ± 0.0644`** | **`68.99 ± 4.53%`** | `423.6 ± 27.8` |
| *Tham khảo bài báo (Table 4c)* | *Gán nhãn thủ công* | — | *0.7067* | *71.13%* *(RI 0.8921, Prec 73.66%)* | — |

* **Kiểm chứng tái lập bit-exact (`seed=0`):** Toàn bộ SHA-256 của `trajectory.npy`, `frame_fv.txt` và phân cấp cụm `FINCH` của cả `E1` lẫn `E2` trong Phase 4 Cold Run khớp **100%** với chuẩn Phase 3 (`quality_reproduced = true`).

---

## 5. Danh mục file bằng chứng (Artifact Index)

* Báo cáo tổng hợp Phase 4: `phase4-cold-run/summary.json`, `phase4-cold-run/report.html`, `phase4-cold-run/run.log`
* Bảng CSV đối chứng: `phase4-cold-run/ablation_performance.csv`, `phase4-cold-run/ablation_quality.csv`, `phase4-cold-run/baseline_timings.csv`, `phase4-cold-run/baseline_scores.csv`
* Chuẩn 10 seed & tiền kiểm: `phase4-cold-run/phase3_reference.json`, `phase4-cold-run/preflight.json`
* Kết quả từng cảnh: `phase4-cold-run/E1/{scene01,scene02}/{profile.json,profile.csv,segments.csv,prediction_seconds.csv}`, `phase4-cold-run/E2/{scene01,scene02}/{profile.json,profile.csv,segments.csv,prediction_seconds.csv}`
* Script runner: `benchmark_ravee_orig.py`, `phase4-cold-run/benchmark_phase4.py`, `phase4-cold-run/run_phase4.ps1`, `phase4-cold-run/summarize_phase4.py`
* Dữ liệu nguồn & Ground Truth: `D:\Solve4X\{scene01,scene02}\` (`scene01.mp4`, `scene02.mp4`, `*_vid.json`) và bản 15 FPS tại `%TEMP%\RAVEE-Solve4X-15fps\`
