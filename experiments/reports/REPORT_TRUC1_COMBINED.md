# Tóm tắt Tổng hợp Trụ 1 — Đối chứng Liên Bộ Dữ liệu (Solve4X vs IKEA ASM)

> **Hệ thống phần cứng chung:** Intel Core i5-11400H (12 luồng), NVIDIA GeForce GTX 1650 (4 GiB VRAM), Windows 10 (AC High Performance).
> **Hệ thống đối chứng:** `M0` (`RAVEE_org` bản gốc) vs `E1` (`RAVEE_optz` CPU W=6 + FV opt) vs `E2` (`RAVEE_optz` CUDA W=6 + FV opt).

---

## 1. Bảng so sánh song song Solve4X vs IKEA ASM

| Hạng mục | Solve4X (`M0` vs `E1` vs `E2`) | IKEA ASM `Lack_TV_Bench` (`M0` vs `E2`) |
| --- | --- | --- |
| **Quy mô tập dữ liệu** | 2 video (`scene01`, `scene02`, cam 2), `9,194` frame @ 15 FPS, **`614` giây**, `K = 8` | 20 video (`dev3` top-view), `36,465` frame @ 15 FPS, **`2,440` giây**, `K = 6–10` (13 lớp) |
| **Thời gian Cold Run tổng** | `M0`: **3,380.3 s** (56.3 ph)<br>`E1`: **1,184.9 s** (19.8 ph)<br>`E2`: **857.8 s** (14.3 ph) | `M0`: **12,052.4 s** (200.9 ph)<br>`E2`: **3,845.6 s** (64.1 ph) |
| **Tăng tốc tổng (`vs M0`)** | `E1`: **2.85×**<br>`E2`: **3.94×** *(1.38× vs E1)* | `E2`: **3.13×** tổng<br>*(theo video: `3.14 ± 0.28×`, `2.79–3.73×`)* |
| **Tăng tốc từng chặng (`E2 / M0`)** | Pre: `1.26×` \| IDT: **`4.09×`** \| FV: **`3.86×`** \| FINCH: `0.94×` | Pre: `1.08×` \| IDT: **`3.42×`** \| FV: **`2.31×`** \| FINCH: `1.21×` |
| **Peak RAM Docker (cgroup)** | `E1`: `4.68 GiB` \| `E2`: **`5.65 GiB`** (`< 6 GiB`) | `M0`: `1.99 GiB` \| `E2`: **`3.45 GiB`** (`< 6 GiB`) |
| **Peak RAM Fisher Vector (RSS)** | `M1`: `2.80 GiB` → `E1`: `1.69 GiB` / `E2`: **`1.63 GiB`** | `M0`: `1.20 GiB` → `E2`: **`0.55 GiB`** *(−54%)* |
| **Peak VRAM & Nhiệt độ GPU (`E2`)** | **`2.07 GiB`** (`51.9%` / 4 GiB) \| **`51 °C`** | **`2,122 MiB`** (`51.8%` / 4 GiB) \| **`56 °C`** |
| **Raw ARI (đa seed)** | `M0` (1 lượt): `0.2278`<br>`E1` (10 seed): `0.2084 ± 0.0204`<br>`E2` (10 seed): `0.2039 ± 0.0268` | `M0` (5 lượt, mean 20 vid): `0.1594 ± 0.0063`<br>`E2` (5 seed, mean 20 vid): **`0.2125 ± 0.0160`** *(**+0.0531**)* |
| **Oracle ARI (đa seed, Pooled)** | `M0` (1 lượt): `0.4876`<br>`E1` (10 seed): `0.4912 ± 0.0603`<br>`E2` (10 seed): `0.4785 ± 0.0644` | `M0` (5 lượt): `0.4847 ± 0.0257`<br>`E2` (5 seed): **`0.5092 ± 0.0256`** *(**+0.0245**)* |
| **Oracle Accuracy (đa seed, Pooled)** | `M0` (1 lượt): `70.36%`<br>`E1` (10 seed): `70.67 ± 4.02%`<br>`E2` (10 seed): `68.99 ± 4.53%` | `M0` (5 lượt): `67.47 ± 0.58%`<br>`E2` (5 seed): **`68.22 ± 0.70%`** *(**+0.75 pp**)* |
| **Độ ổn định & Tính tái lập** | Bit-exact 100% SHA-256 khi khóa `seed=0` (`E1`, `E2`) | Robustness 10 lượt (`0007`, 45 cặp): `E2` ngang `M0` (`Jaccard 0.4883` vs `0.4872`, `ARI 0.5598` vs `0.5782`); khóa seed tái lập `1.0000` |

---

## 2. Kết luận kỹ thuật chốt Trụ 1

1. **Hiệu năng tăng tốc vượt mốc 3× nhất quán trên cả hai bộ dữ liệu (`3.94×` trên Solve4X và `3.13×` trên IKEA ASM) trong giới hạn phần cứng laptop phổ thông:** Trên GTX 1650 (4 GiB VRAM), `E2` chỉ dùng ~`51.8%` VRAM (`~2.07 GiB`), nhiệt độ tối đa `51–56 °C`, RAM Docker dưới ngưỡng `6 GiB` và RAM FV giảm tới `42–54%`.
2. **Lý do Solve4X đạt `3.94×` trong khi IKEA ASM đạt `3.13×`:**
   * **Độ dài video & số trajectory:** Video Solve4X dài hơn nhiều (`5,883` và `3,311` frame; ~350k–880k trajectory) nên cơ chế giảm mẫu `fit_samples = 100,000` ở FV phát huy tối đa (**`3.86×`**) và chi phí khởi chạy/ghép chunk Docker được khấu hao tốt (`IDT 4.09×`).
   * Ngược lại, 20 video IKEA ASM ngắn hơn (trung bình `1,823` frame, `67,329` trajectory < `100,000`) nên FV chủ yếu hưởng lợi từ song song hóa + NumPy posterior (**`2.31×`**), cộng thêm overhead khởi tạo container lặp lại 20 lần khiến tổng speedup ổn định ở mức **`3.13×`** (`IDT 3.42×`).
3. **Chất lượng phân cụm được bảo toàn hoàn toàn — thậm chí cải thiện trên tập lớn đa video:** Trên Solve4X (10 seed), `E1` và `E2` nằm gọn trong dải tham chiếu của `M0`; trên IKEA ASM (5 lượt × 20 video = 100 bản ghi/hệ thống), **`E2` vượt `M0` trên cả 10/10 chỉ số** (nổi bật `Raw ARI +0.0531`, `Pooled Oracle ARI +0.0245`, `Oracle Accuracy +0.75 pp`), đồng thời bổ sung khả năng tái lập tất định `100%` qua `RAVEE_FV_SEED`.
4. **Quy tắc chọn chế độ vận hành thực tế (`E2` GPU vs `E1` CPU):**
   * **Mặc định dùng `E2` (`RAVEE_IDT_BACKEND=cuda`, `W=6`)** cho video quy trình chuẩn (góc quay cận/trung, video dài, batch nhiều video) để đạt tốc độ nhanh nhất (`3.1×–3.9×`) và tiết kiệm thời gian chờ đáng kể.
   * **Chuyển sang `E1` (`RAVEE_IDT_BACKEND=cpu`, `W=6`)** khi máy không có GPU NVIDIA tương thích hoặc khi xử lý **cảnh quay góc rộng rất xa, nền tĩnh ít texture** (như ca sàn `0033`/`0034` của IKEA ASM) để tránh hiện tượng làm mượt `winsize=11` (FP32) của CUDA Farneback đẩy các đoạn cử động cực nhỏ xuống dưới ngưỡng cứng `<= 63` trajectory/frame của local PCA.

---

*Xem báo cáo chi tiết từng bộ dữ liệu tại [REPORT_SOLVE4X.md](REPORT_SOLVE4X.md) và [REPORT_IKEA_ASM.md](REPORT_IKEA_ASM.md).*
