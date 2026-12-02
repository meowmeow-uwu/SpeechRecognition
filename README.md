
# Đồ án Xử lý Tiếng nói — Nhận dạng Nguyên âm & Từ đơn Rời rạc

Hệ thống nhận dạng tiếng nói không phụ thuộc người nói (Speaker-Independent) triển khai qua 4 bài toán tăng dần từ đặc trưng phổ cơ bản đến mô hình Markov ẩn (HMM):

1. **BT1 (20%):** Nhận dạng 5 nguyên âm (`/a/`, `/e/`, `/i/`, `/o/`, `/u/`) bằng đặc trưng phổ **FFT** ($N_{\text{FFT}} \in \{512, 1024, 2048\}$) và khoảng cách Euclidean.
2. **BT2 (30%):** Nhận dạng 5 nguyên âm bằng đặc trưng **MFCC** (13 chiều) kết hợp phân cụm **K-Means** ($K \in \{2, 3, 4, 5\}$).
3. **BT3 (20%):** Nhận dạng 5 nguyên âm bằng **MFCC** ($13, 26, 39$ chiều) và **HMM** (`nStates` $\in \{3, 4, 5\}$, `nMixes` $\in \{1, 2, 3\}$).
4. **BT4 (30%):** Nhận dạng **52 từ đơn rời rạc** bằng **MFCC** (39 chiều) và **HMM**, đóng gói sẵn pipeline suy luận nhanh phục vụ kiểm thử tại chỗ đầu buổi thi.

> **Mốc nộp bài:** Trước **20h00 ngày 11/12/2026** (khóa link sau 05 phút).
> **Sản phẩm bàn giao:** Báo cáo PDF ($\le 20$ trang, trình bày step-by-step + hình ảnh + số liệu, không chép lý thuyết), Mã nguồn GitHub (có lịch sử commit từng thành viên), và Slide PDF (thời lượng trình bày **20 phút**).

---

## 1. Dữ liệu Thực nghiệm

* **Bộ dữ liệu Nguyên âm (BT1 – BT3):**
  * `data/NguyenAmHuanLuyen-16k/`: **30 speakers** (30 thư mục con $\times$ 5 nguyên âm = **150 file `.wav`**).
  * `data/NguyenAmKiemThu-16k/`: **13 speakers** (13 thư mục con $\times$ 5 nguyên âm = **65 file `.wav`**).
* **Bộ dữ liệu Từ đơn rời rạc (BT4):**
  * `data/BT4_Words_Train/`: **20 speakers** (`A` – `T`, mỗi speaker 52 từ) kèm file ánh xạ nhãn `TextLabels`.
  * Tập kiểm thử BT4: GV cung cấp đầu buổi thi để chạy đánh giá tại chỗ.

---

## 2. Cấu trúc Thư mục Dự án

```text
SpeechRecognition/
├── .gitignore                      # Chặn file .wav nặng; giữ lại models/*.pkl và outputs/
├── README.md                       # Tài liệu phân công, luồng Git và hướng dẫn chạy
├── requirements.txt                # Danh sách thư viện Python
│
├── data/                           # Chỉ commit .gitkeep, KHÔNG push file .wav lên GitHub
│   ├── NguyenAmHuanLuyen-16k/      # 30 thư mục speaker (150 file train)
│   ├── NguyenAmKiemThu-16k/        # 13 thư mục speaker (65 file test)
│   └── BT4_Words_Train/            # 20 thư mục speaker (A -> T) + file TextLabels
│
├── src/
│   ├── core/                       # Module lõi dùng chung (đóng băng API sau ngày 03/12)
│   │   ├── __init__.py
│   │   ├── vad.py                  # Phân đoạn tiếng nói / khoảng lặng (STE + ZCR) & lấy 1/3 giữa
│   │   ├── features.py             # Trích xuất FFT (512/1024/2048) & MFCC (13/26/39 chiều)
│   │   ├── dataset_vowels.py       # Nạp động 30 thư mục train / 13 thư mục test kèm speaker_id
│   │   ├── metrics.py              # Tính Accuracy, xuất bảng log Đúng/Sai từng file ra CSV
│   │   └── plotting.py             # Vẽ 5 vector đặc trưng, đường hội tụ EM, Confusion Matrix
│   │
│   ├── bt1_fft/                    # [TV1] Thực nghiệm BT1 (FFT + Euclidean)
│   │   └── run_bt1.py
│   │
│   ├── bt2_mfcc_kmeans/            # [TV1] Thực nghiệm BT2 (MFCC-13 + K-Means K=2..5)
│   │   ├── kmeans_matcher.py
│   │   └── run_bt2.py
│   │
│   ├── bt3_hmm_vowels/             # [TV2] Thực nghiệm BT3 (HMM 5 nguyên âm)
│   │   ├── hmm_train.py            # GroupKFold 5-fold (24 train / 6 val), vẽ EM, re-train 30 spk
│   │   └── hmm_predict.py          # Nạp models/bt3/model_*.pkl, chấm 13 spk test (65 file)
│   │
│   └── bt4_hmm_words/              # [TV3] Thực nghiệm BT4 (HMM 52 từ đơn + Script thi)
│       ├── dataset_words.py        # Đọc 20 speakers A-T & ánh xạ nhãn từ TextLabels
│       ├── hmm_train.py            # Tinh chỉnh nStates, nMixes (1..3), re-train & lưu 52 .pkl
│       └── hmm_predict.py          # Nhận --test_dir để chạy chấm trực tiếp đầu buổi thi
│
├── models/                         # Lưu trọng số HMM tối ưu đã huấn luyện (.pkl)
│   ├── bt3/                        # model_a.pkl ... model_u.pkl
│   └── bt4/                        # 52 file model_<tu>.pkl
│
└── outputs/                        # Lưu bảng số liệu (.csv) & biểu đồ (.png) báo cáo
    ├── bt1/
    ├── bt2/
    ├── bt3/
    └── bt4/
```

---

## 3. Phân chia Nhiệm vụ (3 Thành viên)

| Thành viên  | Nhánh Git            | Thư mục sở hữu độc quyền                                                                                                     | Nhiệm vụ Code & Thực nghiệm                                                                                                                                                                                                                                                 | Nhiệm vụ Báo cáo & Slide                                                                                                                                                        |
| :------------ | :-------------------- | :---------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **TV1** | `feat/core-bt1-bt2` | • `src/core/{vad,features,dataset_vowels}.py`• `src/bt1_fft/`• `src/bt2_mfcc_kmeans/`• `outputs/bt1/`, `outputs/bt2/` | • Xây dựng VAD (STE + ZCR), trích xuất FFT/MFCC, loader 30/13 speakers.• Chạy thực nghiệm BT1 ($N_{\text{FFT}} = 512, 1024, 2048$).• Chạy thực nghiệm BT2 baseline & nâng cao K-Means ($K = 2, 3, 4, 5$).                                                     | • Viết mục Tiền xử lý + BT1 + BT2 (step-by-step, biểu đồ 5 vector, bảng accuracy, confusion matrix).• Ghép và căn chỉnh tổng thể Báo cáo PDF ($\le 20$ trang). |
| **TV2** | `feat/utils-bt3`    | • `src/core/{metrics,plotting}.py`• `src/bt3_hmm_vowels/`• `models/bt3/`, `outputs/bt3/`                                 | • Xây dựng module xuất log Đúng/Sai từng file và vẽ Confusion Matrix highlight max đúng/sai.• Chạy lưới `GroupKFold(5)` trên 30 speakers cho BT3 ($3 \times 3 \times 3 = 27$ cấu hình), vẽ hội tụ EM, re-train và chấm 65 file test.                 | • Viết mục BT3 (bảng chọn siêu tham số CV, đường hội tụ EM, confusion matrix test).• Thiết kế khung Slide PDF (căn chuẩn 20 phút thuyết trình).                 |
| **TV3** | `feat/bt4-words`    | • `src/bt4_hmm_words/`• `models/bt4/`, `outputs/bt4/`                                                                       | • Xây dựng parser đọc 20 speakers (`A`–`T`) và file `TextLabels`.• Huấn luyện HMM 39 chiều cho 52 từ, tối ưu `nStates` và `nMixes` ($1..3$), lưu 52 file `.pkl` vào `models/bt4/`.• Hoàn thiện `hmm_predict.py --test_dir` cho buổi thi. | • Viết mục BT4 + hướng dẫn chạy test tại chỗ.• Kiểm tra chéo toàn bộ số liệu giữa code, báo cáo và slide; chạy diễn tập demo ngày thi.                      |

---

## 4. Lộ trình Thực hiện (02/12 – 11/12/2026)

| Giai đoạn                           | Thời gian     | Mục tiêu hoàn thành                                                                                                                                                                               |
| :------------------------------------ | :------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Mốc 1: Khóa Core**          | 02/12 – 03/12 | TV1 và TV2 hoàn thiện toàn bộ 5 file trong `src/core/`, tạo Pull Request merge vào `main`. TV3 hoàn thiện `dataset_words.py`.                                                          |
| **Mốc 2: Thực nghiệm**       | 04/12 – 07/12 | • TV1 chốt số liệu & biểu đồ BT1, BT2.• TV2 chốt bảng CV, biểu đồ hội tụ EM & kết quả test BT3.• TV3 chốt 52 checkpoint `models/bt4/*.pkl` & ma trận nhầm lẫn validation BT4. |
| **Mốc 3: Báo cáo & Slide**   | 08/12 – 09/12 | Từng thành viên điền số liệu, ảnh kết quả và phân tích lỗi vào phần báo cáo và slide được phân công.                                                                          |
| **Mốc 4: Tổng duyệt & Nộp** | 10/12 – 11/12 | Chạy thử lệnh kiểm thử BT4 giả lập ngày thi; rà soát giới hạn $\le 20$ trang PDF; nộp bài trước **20h00 ngày 11/12/2026**.                                                   |

---

## 5. Luồng Làm việc Git & Quy tắc Chống Conflict

Vì GV đánh giá quá trình làm việc thông qua lịch sử commit trên GitHub, cả nhóm tuân thủ nghiêm ngặt quy trình sau:

### 5.1. Cấu hình định danh cá nhân (Bắt buộc trước commit đầu tiên)

Mỗi thành viên kiểm tra trên máy cá nhân để đảm bảo GitHub ghi nhận đúng đóng góp của từng người:

```bash
git config user.name "<Ten_Cua_Ban>"
git config user.email "<Email_GitHub_Cua_Ban>"
```

### 5.2. Sơ đồ nhánh (Feature Branching)

```text
main (nhánh ổn định, chỉ nhận code qua Pull Request)
 ├── feat/core-bt1-bt2   (TV1)
 ├── feat/utils-bt3      (TV2)
 └── feat/bt4-words      (TV3)
```

* **Khởi tạo nhánh cá nhân từ `main`:**
  ```bash
  git checkout main
  git pull origin main
  git checkout -b feat/<ten-nhanh-cua-ban>
  ```
* **Quy tắc chống xung đột (Zero-Conflict Rule):**
  1. Tuyệt đối **không push trực tiếp lên `main`**.
  2. Mỗi người chỉ chỉnh sửa các file nằm trong **thư mục sở hữu độc quyền** của mình (Mục 3).
  3. Sau ngày **03/12**, thư mục `src/core/` được khóa giao diện hàm. Nếu cần bổ sung tham số trong `src/core/`, phải báo cả nhóm và merge PR riêng trước khi người khác kéo về.

### 5.3. Quy tắc Commit & Pull Request

* Chia nhỏ commit theo từng bước thực nghiệm (tránh dồn 1 commit lớn cuối kỳ), dùng tiền tố rõ nghĩa:
  * `feat(vad): ...` — thêm chức năng mới
  * `exp(bt2): ...` — chạy thực nghiệm và cập nhật kết quả/biểu đồ
  * `fix(bt3): ...` — sửa lỗi xử lý dữ liệu hoặc siêu tham số
  * `docs: ...` — cập nhật tài liệu hướng dẫn
* Khi hoàn thành một cột mốc, đẩy nhánh lên GitHub và mở **Pull Request** vào `main`:
  ```bash
  git add .
  git commit -m "exp(bt1): evaluate FFT dimensions 512, 1024, 2048 on 13 test speakers"
  git push -u origin feat/<ten-nhanh-cua-ban>
  ```
* Sau khi PR được merge vào `main`, các thành viên khác đồng bộ về nhánh của mình bằng:
  ```bash
  git checkout feat/<ten-nhanh-cua-ban>
  git pull origin main
  ```

---

## 6. Cài đặt & Hướng dẫn Chạy Thực nghiệm

### 6.1. Cài đặt môi trường

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 6.2. Lệnh chạy từng bài tập

* **Bài 1 (Nhận dạng nguyên âm — Đặc trưng FFT):**
  ```bash
  python -m src.bt1_fft.run_bt1
  ```
* **Bài 2 (Nhận dạng nguyên âm — MFCC 13 chiều & Phân cụm K-Means):**
  ```bash
  python -m src.bt2_mfcc_kmeans.run_bt2
  ```
* **Bài 3 (Nhận dạng nguyên âm — MFCC & HMM):**
  ```bash
  # Bước 1: Chạy GroupKFold CV (30 speakers), vẽ hội tụ EM và re-train mô hình tối ưu
  python -m src.bt3_hmm_vowels.hmm_train
  # Bước 2: Đánh giá trên tập kiểm thử (13 speakers - 65 file)
  python -m src.bt3_hmm_vowels.hmm_predict --test_dir data/NguyenAmKiemThu-16k
  ```
* **Bài 4 (Nhận dạng 52 từ đơn rời rạc — MFCC 39 chiều & HMM):**
  ```bash
  # Bước 1: Huấn luyện và tinh chỉnh siêu tham số trên 20 speakers (A-T)
  python -m src.bt4_hmm_words.hmm_train --train_dir data/BT4_Words_Train
  # Bước 2: Chạy kiểm thử tại chỗ với thư mục test GV cung cấp đầu buổi thi
  python -m src.bt4_hmm_words.hmm_predict --test_dir <DUONG_DAN_THU_MUC_TEST_GV_PHAT>
  ```
