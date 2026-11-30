# Báo cáo Thực nghiệm Trụ 3 — Đánh giá & Tối ưu Tính năng Gán nhãn Hoạt động AI (Solve4X)

> **Hệ thống đánh giá:** `RAVEE_optz` tích hợp TwelveLabs Pegasus 1.6 (`twelvelabs==1.3.8`, API đồng bộ v1.3 `/analyze` với `SyncResponseFormat(type="json_schema")`) chạy trực tiếp trên đầu ra phân cụm `E2` (CUDA W=6 + FV opt, `seed=0`, `K=8`) của Trụ 1.
> **Trạng thái kiểm thử mã nguồn:** `325 PASS / 0 FAIL / 0 ERROR` (`2 skipped`) trên bộ unit test offline `RAVEE_optz/tests/` (0 gọi mạng ngoài trong test).

---

## 1. Tóm tắt điều hành (Executive Summary)

Trụ 3 kiểm định toàn diện bài toán gán nhãn hoạt động tự động bằng Video Language Model (TwelveLabs `pegasus1.6`) trên tập chuẩn **Solve4X** (`2` cảnh, `31` phân đoạn TW-FINCH từ `E2`, `614` giây tổng / `486` giây có nhãn nghiệp vụ), đi từ chẩn đoán lỗi thực tế ở Baseline gốc (`B0`), vá lỗi & tối ưu mã nguồn (`Phase 2A`), tới thực nghiệm định lượng hai chế độ **Closed-set End-to-End** (`O2`) và **Open-vocab HITL** (`O1`), cùng kiểm định độ lặp lại (`O2-Repeat`).

| Giai đoạn / Cấu hình | Chế độ | Parse OK | `all_614s` Acc / F1 / ARI | `labeled_only` (`486 s`) Acc / F1 / ARI | Open-vocab Semantic Score (`24` đoạn) | Chi phí / Độ trễ (2 video) |
| --- | --- | :-: | :-: | :-: | :-: | --- |
| **Cluster Oracle (`K=8`)** | Trần cụm | — | `54.07%` / `30.47%` / `0.2705` | `60.49%` / `37.96%` / `0.3701` | — | — |
| **Segment Oracle (Trụ 1 chặt)** | Trần đoạn | — | **`66.29%`** / `38.65%` / **`0.4595`** | **`73.25%`** / `51.20%` / **`0.6180`** | — | — |
| **Segment Oracle (đủ 31 đoạn)** | Trần đoạn | — | `66.94%` / `39.72%` / `0.4653` | `74.28%` / `52.37%` / `0.6220` | — | — |
| **`B0-Indiv` (gốc, 31 req)** | Open-vocab | `67.74%` *(21/31)* | `0.00%` *(exact match)* | `0.00%` *(exact match)* | — *(cạn quota ở đoạn 23/31)* | `417.29 s` analyze, **`1,345,619` in-tok** *(lỗi `ffprobe`)* |
| **`B0-Batch` (gốc, 2 req)** | Open-vocab | `100.0%` *(31/31)* | `0.00%` *(exact match)* | `0.00%` *(exact match)* | `31.25%` *(7.5/24)* \| weighted `21.68%` | `34.17 s` analyze, `125,131` in-tok |
| **`O2-Closed-Global` (14 nhãn)** | Closed-set | `100.0%` *(31/31)* | `15.31%` / `13.02%` / `0.1820` | `16.67%` / `13.96%` / `0.2329` | — *(nhầm chéo quy trình `48.86%` s)* | `36.84 s` analyze (`0.00 s` upload) |
| **`O2-Closed-Scene` (8 nhãn)** | Closed-set | **`100.0%`** *(31/31)* | **`40.88%`** / `22.77%` / **`0.3677`** *(s01: **`52.67%`**)* | **`48.97%`** / `26.50%` / **`0.5300`** *(s01: **`64.76%`**)* | — *(0% nhầm chéo quy trình)* | `35.26 s` analyze (`125,341` in-tok) |
| **`O2-Closed-Guided` (+ Glossary)** | Closed-set | **`100.0%`** *(31/31)* | `37.62%` / **`24.14%`** / `0.2540` *(s02: **`54.30%`**)* | `44.86%` / **`27.04%`** / `0.3530` *(s02: **`64.33%`**, ARI `0.5961`)* | — *(triệt tiêu 100% lỗi `61 s` trên s02)* | `40.70 s` analyze (`0.00 s` upload) |
| **`O1-Open-Opt` (Top-1 / Top-3)** | Open-vocab HITL | **`100.0%`** *(31/31)* | — *(chấm ngữ nghĩa HITL)* | — *(0% Unclear, 0 ảo giác)* | **Top-1: `41.67%`** (`+10.42 pp`)<br>**Top-3: `47.92%`** (`+16.67 pp`, Useful **`70.83%`**) | `41.42 s` analyze (`0.00 s` upload) |
| **`O2-Repeat` (`3` lượt live, `T=0.0`)** | Độ lặp lại (`O2-Scene`) | `100.0%` *(6/6 req)* | **`34.04 ± 5.92%`** / `19.70 ± 2.66%` / `0.3304 ± 0.0323` | **`40.74 ± 7.13%`** / `22.81 ± 3.20%` / `0.4999 ± 0.0261` | Pairwise: **`76.35%`** seg / **`79.91%`** s *(r2=r3 `100%`)* | `15.24–21.39 s/video`, `0` lỗi / `0` retry |

---

## 2. Thiết lập thực nghiệm & Dữ liệu đầu vào

* **Đầu vào khóa cố định từ Trụ 1 (`phase4-cold-run/E2/`):** Sử dụng nguyên vẹn đầu ra phân cụm `E2` (`RAVEE_optz`, CUDA `W=6`, `seed=0`, `K=8`, FV `mode="optimized"`, `fit_samples=100000`, `gmm_tol=0.003`) để cô lập hoàn toàn sai số của mô-đun gán nhãn AI khỏi sai số phân đoạn:

| Cảnh | Video đầu vào (`experiments/truc3/videos/`) | Kích thước | Độ phân giải / FPS / Frame | Thời lượng | SHA-256 (khớp 100% `E2/profile.json`) | Số đoạn E2 | Giây chấm (`all` / `labeled` / `Not specified`) |
| --- | --- | :-: | :-: | :-: | --- | :-: | :-: |
| `scene01` | `scene01_cam2_15fps.mp4` | `71.33 MB` (`68.03 MiB`) | `1280×720` / `15.0` / `5,883` | `392.20 s` | `459acbd0aabe390cb2e277e2b8e4ae9fa7e0245eba03546607795a93f407e656` | `20` | `393 s` (`315 s` / `78 s`) |
| `scene02` | `scene02_cam2_15fps.mp4` | `34.84 MB` (`33.22 MiB`) | `1280×720` / `15.0` / `3,311` | `220.73 s` | `9cf2e1a5d8b5226b9829aaa6c0d09da25ee387b4428b8f4b0dbf8dd961c69023` | `11` | `221 s` (`171 s` / `50 s`) |
| **Tổng** | **2 video 15 FPS** | `106.17 MB` (`101.25 MiB`) | `9,194` frame | `612.93 s` | Khớp bit-exact 2/2 | **`31` đoạn** | **`614 s`** (`486 s` / `128 s`) |

* **Taxonomy chuẩn Ground Truth (`D:\Solve4X\scene0{1,2}\scene0{1,2}_vid.json`):** Gồm **13 nhãn hoạt động nghiệp vụ duy nhất** (`35` khoảng GT, tổng `511.31 s` nhãn gốc; chỉ trùng 1 nhãn `Pick asset from warehouse` giữa 2 cảnh) cộng lớp `"Not specified"` cho khoảng trống trên lưới 15 FPS → bầu đa số từng giây theo đúng `benchmark_ravee_orig.solve4x_truth()`:
  * **`scene01`** (*Asset disbursement to clients* — 7 lớp + `"Not specified"`): `Chat`, `Check asset quality`, `Check-Out asset to user`, `Enter room`, `Handover asset to user`, `Leave room`, `Pick asset from warehouse`.
  * **`scene02`** (*New asset inventory* — 7 lớp + `"Not specified"`): `Create system entry for asset`, `Install and configure asset`, `Move asset to storage`, `Pick asset from self service desk`, `Pick asset from warehouse`, `Test asset quality and functionality`, `Unpack asset`.
* **Mô hình & Giao thức API:** TwelveLabs SDK chính thức `twelvelabs==1.3.8` trên Python `3.14.0` (`RAVEE_optz/.venv`), endpoint **v1.3 đồng bộ `client.analyze`** với `model_name="pegasus1.6"` và `response_format=SyncResponseFormat(type="json_schema", ...)` (không dùng các endpoint cũ đã sunset như `gist`/`summarize`/`generate`). Upload trực tiếp nguyên file (`assets.create(method="direct")`, giới hạn cứng `200 MB`, truyền `on_upload=lambda p, s: True` để vượt ngưỡng xác nhận `64 MiB` của `scene01_cam2_15fps.mp4`).

---

## 3. Phân rã trần lý thuyết Oracle (Cluster vs Segment)

Kết quả đối chiếu tại [oracle_reference.json](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/oracle_reference.json) (khớp bit-exact `phase4-cold-run/E2/summary.json` ở sai số `< 1e-12`) làm rõ bản chất hai loại trần chất lượng trên cùng phân hoạch `E2`:

| Tập chấm | Phạm vi (`n` giây) | Cluster Oracle (`cluster_id 0..7`) Acc / Macro-F1 / ARI | Segment Oracle (Trụ 1 chặt) Acc / Macro-F1 / ARI | Segment Oracle (đủ 31 đoạn) Acc / Macro-F1 / ARI |
| --- | :-: | :-: | :-: | :-: |
| **`all_614s`** | `scene01` (`393 s`) | `46.56%` (`183`) / `24.80%` / `0.1275` | **`63.61%`** (`250`) / `39.44%` / **`0.3860`** | `64.12%` (`252`) / `40.88%` / `0.3879` |
| **`all_614s`** | `scene02` (`221 s`) | `67.42%` (`149`) / `42.63%` / `0.5141` | **`71.04%`** (`157`) / `46.98%` / **`0.5485`** | `71.95%` (`159`) / `47.58%` / `0.5648` |
| **`all_614s`** | **Combined (`614 s`)** | **`54.07%`** (`332`) / `30.47%` / `0.2705` | **`66.29%`** (`407`) / `38.65%` / **`0.4595`** | **`66.94%`** (`411`) / `39.72%` / `0.4653` |
| **`labeled_only`** | `scene01` (`315 s`) | `53.65%` (`169`) / `30.66%` / `0.1775` | `73.97%` (`233`) / `55.96%` / `0.5446` | `74.60%` (`235`) / `57.49%` / `0.5454` |
| **`labeled_only`** | `scene02` (`171 s`) | `73.10%` (`125`) / `51.55%` / `0.5941` | `71.93%` (`123`) / `51.59%` / `0.5838` | `73.68%` (`126`) / `52.25%` / `0.6029` |
| **`labeled_only`** | **Combined (`486 s`)** | **`60.49%`** (`294`) / `37.96%` / `0.3701` | **`73.25%`** (`356`) / `51.20%` / **`0.6180`** | **`74.28%`** (`361`) / `52.37%` / `0.6220` |

**Phân tách rõ ranh giới hai nguồn sai số:**
1. **Sai số cố hữu từ phân đoạn TW-FINCH (`~33.1%–33.7%` trên `all_614s`):** Ngay cả một hệ gán nhãn hoàn hảo (Oracle) giữ nguyên 31 biên đoạn `E2` cũng chỉ đạt tối đa **`66.29%`** (chặt Trụ 1, trong đó 5 đoạn `< 1 s` trọn vẹn nhận `"Not specified"`) hoặc **`66.94%`** (đủ 31 đoạn). Nguyên nhân điển hình là hiện tượng *under-segmentation* (gộp nhiều hoạt động vào 1 đoạn dài như `scene02` seg 5 dài `67.5 s` trộn tới 7 lớp GT khiến ngay cả Oracle chỉ đúng `16/67 s = 23.9%`, hay `scene01` seg 1 dài `47.7 s` trộn 4 lớp và `seg 4` dài `68.3 s` trộn 3 lớp).
2. **Lợi ích kiến trúc gán nhãn theo từng phân đoạn thay vì theo ID cụm:** Gán nhãn độc lập cho từng đoạn thời gian nâng trần từ `54.07%` (Cluster Oracle) lên `66.29%–66.94%` (**`+12.22` đến `+12.87 pp`**) vì cùng một cụm TW-FINCH xuất hiện ở các thời điểm khác nhau thường mang ngữ nghĩa nghiệp vụ khác nhau.
3. **Sai số thực sự thuộc về AI Trụ 3:** Chính là khoảng cách **`Gap = AI Acc − Segment Oracle Acc`**.

---

## 4. Đánh giá Baseline gốc (`B0`), 4 lỗi thực tế & Nâng cấp Phase 2A

### 4.1. So sánh thực nghiệm sống `B0-Batch` vs `B0-Indiv` (mã nguồn nguyên bản trước tối ưu)

| Chỉ số (`b0_summary.json`) | `B0-Batch` (`suggest_all_activities`) | `B0-Indiv` (`suggest_activity`) | Tỷ lệ / Chênh lệch |
| --- | :-: | :-: | --- |
| Tổng request phân tích | **2** (`1/video`) | **31** (`1/đoạn`) | `15.5×` số request |
| Thành công / Lỗi / Retry | **2 OK / 0 lỗi / 0 retry** (`31/31` = **100.0%**) | **21 OK / 10 lỗi / 0 retry** (`21/31` = **67.74%**) | Mất `32.26%` đoạn ở Indiv |
| Fallback full-video (`ffprobe = None`) | N/A *(thiết kế gửi full video)* | **31/31 lượt (100%)** bị `window = None` | Gửi toàn video lặp 31 lần |
| Thời gian Upload (cold) | `28.19 s` (`s02`: `19.62 s`, `s01`: `8.57 s`) | `0.00 s` *(cache hit `asset_id`)* | Tái sử dụng asset tốt |
| Tổng Analyze latency (TB/req) | **`34.17 s`** (`17.09 s/req`) | **`417.29 s`** (`19.39 s/req` trên `s01`) | Chậm gấp **`12.21×`** |
| Tổng Wall-time | **`73.19 s`** | **`445.88 s`** | Chậm gấp **`6.09×`** |
| Token tiêu thụ (Input / Output) | **`125,131` in / `2,247` out** | **`1,345,619` in / `2,348` out** | Đốt gấp **`10.75×`** input tokens |
| Số nhãn `"Unclear activity"` | `1 / 31` (`3.23%`) | `0 / 21` (`0.0%`) | — |
| Nhãn duy nhất / `bow_action != n/a` | `21` nhãn / **`0%`** (`31/31` là `not_applicable`) | `16` nhãn / **`0%`** (`21/21` là `not_applicable`) | `bow_action` vô dụng 100% |
| Exact / Normalized Match vs GT | **`0.00%`** (`0/31` đoạn, `0/614 s`) | **`0.00%`** (`0/31` đoạn, `0/614 s`) | Không khớp trực tiếp taxonomy |

### 4.2. 4 lỗi kỹ thuật thực tế phát hiện ở GĐ 0–1 & Bản vá Phase 2A

1. **Lỗi thiếu `ffprobe` trên `PATH` → cạn sạch quota ở `B0-Indiv`:** Khi `shutil.which("ffprobe") is None`, `twelvelabs_provider._container_start_time()` trả `None`, đẩy 100% lời gọi `B0-Indiv` về phân tích toàn bộ video (`~61k–62k input tokens/lượt`). Chỉ sau 22 lượt (~`8,286 s` ≈ 2.30 giờ video), tài khoản TwelveLabs đầu tiên bị `HTTP 422 provider_quota` tại `scene02` seg 3, làm lỗi toàn bộ 9 đoạn cuối.
   * **Bản vá (`twelvelabs_provider.py`):** Bổ sung `_cv2_container_start_time()` (header-only `cv2.VideoCapture`, không decode frame) làm fallback trả `start_time = 0.0`, giúp Pegasus Individual cắt đúng cửa sổ `[start_time, end_time]`.
2. **Luật validator `2–6 words` quá cứng:** Tại `scene01` seg 1, Pegasus trả JSON hoàn toàn hợp lệ `"Sitting down at desk and typing on laptop"` (8 từ) nhưng bị `_clean_label()` loại bỏ bằng `ActivityResponseError`; đồng thời luật này cũng chặn đứng nhãn GT 1 từ `"Chat"` của Solve4X và ép chữ thường làm biến dạng `"Check-Out asset to user"`.
   * **Bản vá (`label_suggester.py`, `batch_label_suggester.py`):** Nới Open-vocab lên `1–10 words` (tự dọn dấu câu cuối); bổ sung chế độ Closed-set (`allowed_labels`) gắn cứng `enum` trong JSON schema và tra cứu canonical không phân biệt hoa/thường giữ nguyên nhãn gốc (`"Chat"`, `"Check-Out asset to user"`).
3. **Nhiễu legacy gói quà (`bow_action`) & Open-vocab vi mô kèm ảo giác:** 100% mẫu ở B0 trả `bow_action = "not_applicable"`; prompt gốc ép mô tả cử động tay vi mô khiến sinh 21 nhãn phân tán và ảo giác `"Handling bottle"` tại `scene02` seg 6 & 9.
   * **Bản vá (`label_suggester.py`, `batch_label_suggester.py`):** Gỡ bỏ hoàn toàn `bow_action` / `tie_new` / `tighten_existing` / `adjust_existing` khỏi prompt và schema; nâng cấp prompt Open-vocab lên mức hoạt động quy trình kèm tham số `include_alternatives=True` (Top-3 HITL), `process_context`, và `temperature=0.0` mặc định cho Batch.
4. **Rủi ro xung đột cache `asset_id` khi đổi tài khoản TwelveLabs:**
   * **Bản vá (`twelvelabs_provider.py`):** Thêm `api_key_namespace(api_key)` (12 ký tự đầu SHA-256, tuyệt đối không lưu raw key) vào tên file cache `assets/<12-hex-ns>_<digest>.json` và digest xác thực, bảo đảm không bao giờ xung đột 403/404 giữa các tài khoản.

* **Kiểm chứng hồi quy offline:** Toàn bộ bộ unit test trong `RAVEE_optz/tests/` (gồm 5 test mới trong [test_ai_upgrades_phase2a.py](file:///D:/Project%202026%20java/RAVEE/RAVEE_optz/tests/test_ai_upgrades_phase2a.py) và 5 file test cập nhật hợp đồng) đạt **`325 PASS / 0 FAIL / 0 ERROR` (`2 skipped`, `18.15 s`)**, giữ tương thích ngược 100% với GUI.

---

## 5. Kết quả Chế độ 1 — Closed-set End-to-End (`O2`)

Tất cả các cấu hình `O2` chạy bằng nhánh Batch (`suggest_all_activities`, `pegasus1.6`, `temperature=0.0`), đạt **100% parse hợp lệ (`31/31` đoạn)**, **0 lỗi / 0 retry**.

### 5.1. Bảng đối chiếu trên `all_614s` (`scene01` 393 s + `scene02` 221 s = `614 s`)

| Phương pháp | `scene01` Acc / F1 / ARI | `scene02` Acc / F1 / ARI | **Combined Acc** | **Combined F1** | **Combined ARI** | Gap vs Seg-Oracle P4 (`66.29%`) | Gap vs Seg-Oracle 31đ (`66.94%`) | Seg Exact `/31` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Cluster Oracle` (`K=8`) | `46.56%` / `24.80%` / `0.1275` | `67.42%` / `42.63%` / `0.5141` | `54.07%` *(332)* | `30.47%` | `0.2705` | `-12.22 pp` | `-12.87 pp` | — |
| `Segment Oracle (Trụ 1 chặt)` | `63.61%` / `39.44%` / `0.3860` | `71.04%` / `46.98%` / `0.5485` | `66.29%` *(407)* | `38.65%` | `0.4595` | `0.00 pp` | `-0.65 pp` | — |
| `B0-Batch` (Open-vocab gốc) | `0.00%` | `0.00%` | `0.00%` *(0)* | `0.00%` | — | `-66.29 pp` | `-66.94 pp` | `0/31` (`0.0%`) |
| `O2-Closed-Global` *(14 nhãn)* | `12.72%` / `15.53%` / `0.2279` | `19.91%` / `21.18%` / `0.3885` | `15.31%` *(94)* | `13.02%` | `0.1820` | `-50.98 pp` | `-51.63 pp` | `11/31` (`35.48%`) |
| **`O2-Closed-Scene`** *(8 nhãn)* | **`52.67%`** / **`32.00%`** / **`0.2990`** | `19.91%` / `21.18%` / **`0.4645`** | **`40.88%`** *(251)* | `22.77%` | **`0.3677`** | **`-25.41 pp`** | **`-26.06 pp`** | **`17/31`** (`54.84%`) |
| **`O2-Closed-Guided`** *(+ Glossary)* | `28.24%` / `18.60%` / `0.1296` | **`54.30%`** / **`36.63%`** / `0.4594` | `37.62%` *(231)* | **`24.14%`** | `0.2540` | `-28.66 pp` | `-29.32 pp` | **`17/31`** (`54.84%`) |

### 5.2. Bảng đối chiếu trên `labeled_only` (`scene01` 315 s + `scene02` 171 s = `486 s`, loại bỏ GT `"Not specified"`)

| Phương pháp | `scene01` Acc / F1 / ARI | `scene02` Acc / F1 / ARI | **Combined Acc** | **Combined F1** | **Combined ARI** | Gap vs Seg-Oracle P4 (`73.25%`) | Gap vs Seg-Oracle 31đ (`74.28%`) |
| --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `Cluster Oracle` | `53.65%` / `30.66%` / `0.1775` | `73.10%` / `51.55%` / `0.5941` | `60.49%` *(294)* | `37.96%` | `0.3701` | `-12.76 pp` | `-13.79 pp` |
| `Segment Oracle (Trụ 1 chặt)` | `73.97%` / `55.96%` / `0.5446` | `71.93%` / `51.59%` / `0.5838` | `73.25%` *(356)* | `51.20%` | `0.6180` | `0.00 pp` | `-1.03 pp` |
| `O2-Closed-Global` *(14 nhãn)* | `14.92%` / `17.18%` / `0.2960` | `19.88%` / `22.56%` / `0.4189` | `16.67%` *(81)* | `13.96%` | `0.2329` | `-56.58 pp` | `-57.61 pp` |
| **`O2-Closed-Scene`** *(8 nhãn)* | **`64.76%`** / **`39.08%`** / **`0.4272`** | `19.88%` / `22.56%` / `0.5443` | **`48.97%`** *(238)* | `26.50%` | **`0.5300`** | **`-24.28 pp`** | **`-25.31 pp`** |
| **`O2-Closed-Guided`** *(+ Glossary)* | `34.29%` / `22.02%` / `0.1546` | **`64.33%`** / **`40.14%`** / **`0.5961`** | `44.86%` *(218)* | **`27.04%`** | `0.3530` | `-28.40 pp` | `-29.42 pp` |

### 5.3. Ba phát hiện định lượng cốt lõi của Chế độ Closed-set

1. **Nhầm chéo quy trình nghiêm trọng khi bỏ ngữ cảnh (`O2-Closed-Global`):** Khi gộp cả 13 nhãn của 2 quy trình vào 1 danh sách phẳng và không truyền `process_context`, độ chính xác gộp lao dốc từ `40.88% → 15.31%` (`-25.57 pp` trên `all_614s`) và `48.97% → 16.67%` (`-32.30 pp` trên `labeled_only`). Đúng **`10 / 31` đoạn (`32.26%`)** — tương đương **`300 / 614 s` (`48.86%` toàn tập)** — bị gán sang nhãn của **quy trình sai** (toàn bộ xảy ra ở `scene01`, vd: `Check-Out asset to user` bị gán sang `Test asset quality and functionality` [`70 s`] và `Create system entry for asset` [`16 s`]; `Pick asset from warehouse` bị gán sang `Move asset to storage` [`32 s`]). Điều này chứng minh khoanh vùng taxonomy theo quy trình là điều kiện tiên quyết trong Video-based Process Mining.
2. **Nghịch lý "Acc thấp – ARI cao" trên `scene02` và hiệu quả triệt tiêu `61 s` của `O2-Closed-Guided`:** Trên `scene02`, `O2-Closed-Scene` chỉ đạt `19.91%` Acc nhưng lại có **`ARI = 0.4645` (`0.5443` trên `labeled_only`)** — cho thấy mô hình phân biệt đúng cấu trúc hoạt động nhưng **tráo có hệ thống đúng 1 cặp nhãn đồng dạng thị giác** (*ngồi gõ laptop*): `Create system entry for asset` → `Test asset quality and functionality` ở cả `seg 4` (`43 s`) và `seg 10` (`18 s`, tổng **`61 s` = `27.6%` toàn cảnh**). Khi `O2-Closed-Guided` cung cấp định nghĩa phân biệt cặp này, lỗi `61 s` bị **triệt tiêu 100%** (và `seg 2` chuyển đúng sang `Install and configure asset`), đẩy `scene02` nhảy vọt **`+34.39 pp`** lên **`54.30%`** (`all_614s`, khớp `8/11` đoạn) và **`64.33%`** (`labeled_only`, chỉ cách Segment Oracle `-7.60 pp`, đồng thời đạt **`ARI = 0.5961` vượt cả Segment Oracle `0.5838`**).
3. **Tác dụng phụ *prompt-anchoring* trên `scene01` và nguyên tắc thiết kế glossary chọn lọc:** Ngược lại, định nghĩa quá rộng cho `Chat` (*"converse without actively handling"*) và `Check-Out` kéo `scene01` seg 4 (`68.3 s`) sang `Chat` (`-37 s` Check-Out, `-22 s` Check quality) và seg 1 (`47.7 s`) sang `Check-Out` (`-22 s`), làm `scene01` giảm từ `52.67% → 28.24%`. **Nguyên tắc rút ra:** Chỉ viết glossary định nghĩa hẹp, có tính tương phản trực tiếp cho **các cặp nhãn đồng dạng thị giác** (như *nhập hệ thống trên laptop* vs *kiểm thử phần cứng*), tránh định nghĩa mở rộng các nhãn phụ như `Chat` hay `Enter room`. *(Lưu ý: riêng `O2-Closed-Scene` trên `scene01` đạt `52.67%` / `64.76%` — vượt cả Cluster Oracle `+6.11 pp` / `+11.11 pp`.)*

---

## 6. Kết quả Chế độ 2 — Open-vocab / HITL (`B0-Batch` vs `O1-Open-Opt`)

Đánh giá trên **24 phân đoạn có hoạt động GT** (`gt_majority_label != "Not specified"`, tổng thời lượng `530.066 s`; loại trừ 7 đoạn `"Not specified"`: `s01` seg 6, 16, 20 và `s02` seg 3, 7, 9, 11) theo thang điểm 3 mức (`0` = sai, `0.5` = gợi ý bán phần hữu ích cho HITL, `1.0` = khớp ngữ nghĩa trực tiếp). Nguồn số liệu: [open_vocab_summary.json](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/results/open_vocab_summary.json) và [open_vocab_scoring_31segments.csv](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/results/open_vocab_scoring_31segments.csv).

| Phạm vi | Hệ thống | Strict Hit (`= 1.0`) Unweighted | Useful Hit (`≥ 0.5`) Unweighted | **Semantic Score** Unweighted | Strict Hit Duration-Weighted | Useful Hit Duration-Weighted | **Semantic Score** Duration-Weighted |
| --- | --- | :-: | :-: | :-: | :-: | :-: | :-: |
| `scene01` (`17` đoạn, `357.80 s`) | `B0-Batch` | `11.76%` (`2/17`) | `52.94%` (`9/17`) | `32.35%` (`5.5/17`) | `1.90%` (`6.80 s`) | `41.18%` (`147.33 s`) | `21.54%` (`77.07 s`) |
| `scene01` (`17` đoạn, `357.80 s`) | `O1-Open-Opt` (Top-1) | `23.53%` (`4/17`) | `64.71%` (`11/17`) | `44.12%` (`7.5/17`) | `19.94%` (`71.33 s`) | `55.38%` (`198.13 s`) | `37.66%` (`134.73 s`) |
| `scene01` (`17` đoạn, `357.80 s`) | `O1-Open-Opt` (Top-3) | **`29.41%`** (`5/17`) | **`76.47%`** (`13/17`) | **`52.94%`** (`9.0/17`) | **`25.90%`** (`92.67 s`) | **`61.67%`** (`220.67 s`) | **`43.79%`** (`156.67 s`) |
| `scene02` (`7` đoạn, `172.27 s`) | `B0-Batch` | `0.00%` (`0/7`) | `57.14%` (`4/7`) | `28.57%` (`2.0/7`) | `0.00%` (`0.00 s`) | `43.92%` (`75.67 s`) | `21.96%` (`37.83 s`) |
| `scene02` (`7` đoạn, `172.27 s`) | `O1-Open-Opt` (Top-1) | **`14.29%`** (`1/7`) | `57.14%` (`4/7`) | **`35.71%`** (`2.5/7`) | **`7.86%`** (`13.53 s`) | **`52.82%`** (`91.00 s`) | **`30.34%`** (`52.27 s`) |
| `scene02` (`7` đoạn, `172.27 s`) | `O1-Open-Opt` (Top-3) | **`14.29%`** (`1/7`) | `57.14%` (`4/7`) | **`35.71%`** (`2.5/7`) | **`7.86%`** (`13.53 s`) | **`52.82%`** (`91.00 s`) | **`30.34%`** (`52.27 s`) |
| **Combined** (`24` đoạn, `530.07 s`) | `B0-Batch` | `8.33%` (`2/24`) | `54.17%` (`13/24`) | **`31.25%`** (`7.5/24`) | `1.28%` (`6.80 s`) | `42.07%` (`223.00 s`) | **`21.68%`** (`114.90 s`) |
| **Combined** (`24` đoạn, `530.07 s`) | **`O1-Open-Opt` (Top-1)** | **`20.83%`** (`5/24`, **2.5×**) | **`62.50%`** (`15/24`) | **`41.67%`** (`10.0/24`, **`+10.42 pp`**) | **`16.01%`** (`84.87 s`, **12.5×**) | **`54.55%`** (`289.13 s`) | **`35.28%`** (`187.00 s`, **`+13.60 pp`**) |
| **Combined** (`24` đoạn, `530.07 s`) | **`O1-Open-Opt` (Top-3)** | **`25.00%`** (`6/24`, **3.0×**) | **`70.83%`** (`17/24`) | **`47.92%`** (`11.5/24`, **`+16.67 pp`**) | **`20.04%`** (`106.20 s`, **15.6×**) | **`58.80%`** (`311.67 s`) | **`39.42%`** (`208.93 s`, **`+17.74 pp`**) |

* **Cải thiện chất lượng và tính hữu dụng cho HITL:**
  * `O1-Open-Opt` đạt **`100%` parse thành công**, **`0 / 31` (`0.0%`) `"Unclear activity"`** (giảm từ `3.23%` ở `B0-Batch`), sinh đủ `2` nhãn thay thế cho `31/31` đoạn (`22` nhãn Top-1 duy nhất), và **xóa sạch hoàn toàn ảo giác `"Handling bottle"`** ở `scene02`.
  * Trên trọng số thời lượng, Strict Hit tăng vọt từ `1.28% → 16.01%` (Top-1, **12.5×**) và **`20.04%`** (Top-3, **15.6×**), vì các đoạn đúng hoàn toàn ở `B0` chỉ là 2 đoạn ngắn (`6.80 s`), trong khi `O1-Open-Opt` gán đúng trực tiếp trên các đoạn dài cốt lõi (`s01` seg 2, 8, 10, 17 và `s02` seg 1 — tổng `84.87 s`, cộng thêm `s01` seg 7 ở Top-3 nâng lên `106.20 s`).

---

## 7. Kiểm định độ lặp lại (`O2-Repeat`) & Hiệu năng hệ thống

### 7.1. Độ lặp lại qua 3 lượt gọi API thật (`best_config = O2-Closed-Scene`, `temperature = 0.0`)

Cả `run2` và `run3` đều bỏ qua local response cache (giữ nguyên cache `asset_id` trên TwelveLabs) và được xác minh gọi API thật 100% (`latency = 15.24–21.39 s`, `input_tokens = 62,368 / 62,973`, `upload = 0.00 s`).

| Lượt | `all_614s` Acc (`s01` / `s02` / **Comb**) | `all_614s` Macro-F1 (Comb) | `all_614s` ARI (Comb) | `labeled_only` Acc (Comb) | `labeled_only` F1 / ARI (Comb) | Seg Exact `/31` |
| --- | :-: | :-: | :-: | :-: | :-: | :-: |
| `run1` *(GĐ 2B)* | `52.67%` / `19.91%` / **`40.88%`** | `22.77%` | `0.3677` | `48.97%` | `26.50%` / `0.5300` | `17/31` |
| `run2` *(live, cách ~25 ph)* | `32.82%` / `26.70%` / **`30.62%`** | `18.16%` | `0.3118` | `36.63%` | `20.96%` / `0.4849` | `13/31` |
| `run3` *(live, kế tiếp `run2`)* | `32.82%` / `26.70%` / **`30.62%`** | `18.16%` | `0.3118` | `36.63%` | `20.96%` / `0.4849` | `13/31` |
| **Mean ± Std (`n = 3`)** | `39.44±11.46%` / `24.43±3.92%` / **`34.04 ± 5.92%`** | **`19.70 ± 2.66%`** | **`0.3304 ± 0.0323`** | **`40.74 ± 7.13%`** | **`22.81 ± 3.20%` / `0.4999 ± 0.0261`** | `14.3 ± 2.3` |

* **Độ đồng thuận từng cặp (3 cặp):**
  * `run2 vs run3` *(chạy nối tiếp trong 1 phút)*: **`31/31` đoạn (`100.00%`)**, **`614/614` giây (`100.00%`)** (trùng khít từng output token: `1,562` và `927`).
  * `run1 vs run2` và `run1 vs run3` *(cách nhau ~25 phút)*: **`20/31` đoạn (`64.52%`)**, **`429/614` giây (`69.87%`)**.
  * **Trung bình 3 cặp:** **`pairwise_segment_agreement = 76.35%`**, **`pairwise_second_agreement = 79.91%`**.

### 7.2. Tổng hợp hiệu năng hệ thống trên toàn bộ 12 request tối ưu (Phase 2B + 2C)

| Chỉ số hệ thống (`api_key_namespace = d84b9a66a32d`) | Kết quả thực đo |
| --- | --- |
| **Tổng request tối ưu (Batch)** | `12 / 12` thành công (**`100.0%`**), **`0` lỗi**, **`0` retry**, **`100.0%`** JSON schema hợp lệ |
| **Upload & tái sử dụng cache `asset_id`** | Chỉ `2` lần upload lạnh ban đầu (`s01`: `203.14 s`, `s02`: `5.07 s`); **`10 / 10` request tiếp theo đạt `100%` cache hit (`0.00 s` upload)** |
| **Độ trễ Analyze mỗi video** | **`15.24 – 21.39 s/video`** (trung bình `18.45 s/video`; tổng 2 video chỉ ~`35–41 s` khi đã cache asset) |
| **Token trung bình mỗi cặp 2 video** | `~125.3k – 125.7k` input tokens, `~2.49k – 3.55k` output tokens |
| **Tiêu thụ quota mỗi cặp 2 video (613 s)** | `612 s / 36,000 s` duration limit (`1.70%` cửa sổ rate-limit; ước tính ~`3.5%` hạn mức Workloads của gói dùng thử mỗi cặp 2 video — so với `B0-Indiv` đốt cạn `100%` chỉ trong 1 lần chạy) |

---

## 8. Hạn chế & Khuyến nghị triển khai

1. **Vai trò bắt buộc của Human-in-the-Loop (HITL) trong RAVEE:** Hai bằng chứng thực nghiệm độc lập — (i) phương sai phục vụ đám mây ngay cả ở `temperature=0.0` (`64.52%` đồng thuận sau ~25 phút dù `100%` trong cùng 1 phút) và (ii) giới hạn thị giác từ góc camera cố định khi phân biệt tác vụ trên màn hình máy tính — khẳng định kiến trúc của `RAVEE_optz` (*chỉ gợi ý, không tự động commit vào Event Log nếu thiếu xác nhận người dùng*) là hoàn toàn đúng đắn. Ở chế độ Open-vocab HITL, hiển thị **Top-3 (`O1-Open-Opt`)** giúp `70.83%` đoạn hoạt động có sẵn gợi ý hữu ích cho người gán nhãn chọn nhanh.
2. **Nguyên tắc cấu hình khi triển khai thực tế:**
   * **Luôn ưu tiên nhánh Batch (`Suggest All`, `temperature=0.0`)** thay vì gọi rời từng đoạn để giữ chi phí tối thiểu (~`35–41 s`, `1` request/video) và tránh cạn quota.
   * **Luôn khoanh vùng `allowed_labels` + `process_context` theo từng quy trình** (tránh danh sách gộp đa quy trình gây ~`49%` nhầm chéo).
   * **Viết glossary chọn lọc (targeted disambiguation):** Chỉ bổ sung định nghĩa ngắn, sắc nét cho những cặp hoạt động có thao tác vật lý giống nhau (vd. *tạo bản ghi hệ thống* vs *kiểm thử phần cứng*), tránh mở rộng định nghĩa các lớp giao tiếp/chuyển tiếp dễ hút nhầm các đoạn dài.
3. **Giới hạn đến từ công đoạn phân đoạn đầu vào (Trụ 1):** Gần `33%` sai số trên `all_614s` là trần cứng của biên phân đoạn TW-FINCH (tiêu biểu là `scene02` seg 5 dài `67.5 s` trộn 7 hoạt động và các đoạn `s01` seg 1, 4, 9). Cải thiện thêm độ chính xác End-to-End vượt mốc `66%` đòi hỏi kết hợp phân đoạn mịn hơn ở Trụ 1 hoặc tách đoạn ở bước duyệt ngữ nghĩa Stage 2 (`semantic_aggregation.py`) kết hợp chỉnh sửa biên thủ công.

---

## Danh mục file bằng chứng (Trụ 3 — Solve4X)

* Audit GĐ 0: [PHASE0_AUDIT.md](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/PHASE0_AUDIT.md)
* Oracle Reference & Script: [compute_oracle_reference.py](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/compute_oracle_reference.py), [oracle_reference.json](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/oracle_reference.json)
* Baseline `B0`: [run_b0_baseline.py](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/run_b0_baseline.py), [b0_summary.json](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/results/b0_summary.json), [b0_review_31segments.csv](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/results/b0_review_31segments.csv)
* Closed-set `O2` (`Scene` & `Global`): [run_o2_closed_set.py](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/run_o2_closed_set.py), [o2_closed_set_summary.json](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/results/o2_closed_set_summary.json), [o2_closed_set_31segments.csv](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/results/o2_closed_set_31segments.csv)
* `O2-Guided`, `O1-Open-Opt` & `O2-Repeat`: [run_phase2c.py](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/run_phase2c.py), [phase2c_summary.json](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/results/phase2c_summary.json), [o2_guided_31segments.csv](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/results/o2_guided_31segments.csv)
* Chấm điểm Open-vocab: [score_open_vocab.py](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/score_open_vocab.py), [open_vocab_summary.json](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/results/open_vocab_summary.json), [open_vocab_scoring_31segments.csv](file:///D:/Project%202026%20java/RAVEE/experiments/truc3/results/open_vocab_scoring_31segments.csv)
* Mã nguồn nâng cấp & kiểm thử offline: [twelvelabs_provider.py](file:///D:/Project%202026%20java/RAVEE/RAVEE_optz/twelvelabs_provider.py), [label_suggester.py](file:///D:/Project%202026%20java/RAVEE/RAVEE_optz/label_suggester.py), [batch_label_suggester.py](file:///D:/Project%202026%20java/RAVEE/RAVEE_optz/batch_label_suggester.py), [test_ai_upgrades_phase2a.py](file:///D:/Project%202026%20java/RAVEE/RAVEE_optz/tests/test_ai_upgrades_phase2a.py)
