# Thông tin học phần

- **Tên học phần:** `Xử lý tiếng nói`
- **Lớp học phần:** `23Nh14`
- **Tên đề tài/bài tập:** `Nhận dạng 5 nguyên âm bằng FFT, MFCC/K-Means và HMM; nhận dạng 52 từ đơn rời rạc bằng MFCC/HMM.`
- **Thành viên:**

  | Họ tên | GitHub ID |
  | --- | --- |
  | `Hoàng Nguyễn Tài Danh` | `meowmeow-uwu` |
  | `Nguyễn Hữu Minh Quân` | `Violetta147` |
  | `Trịnh Minh Đạt` | `MinhDat-AO` |

# Nhận dạng tiếng nói

Dự án gồm 4 bài tập: nhận dạng nguyên âm bằng FFT, MFCC/K-Means và HMM; nhận dạng 52 từ đơn rời rạc bằng MFCC/HMM.

## Cài đặt

Yêu cầu Python và dữ liệu `.wav` đặt trong các thư mục tương ứng dưới `data/`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Chạy chương trình

Chạy các lệnh sau từ thư mục dự án:

```bash
# Bài 1: Nhận dạng nguyên âm bằng FFT
python -m src.bt1_fft.run_bt1

# Bài 2: Nhận dạng nguyên âm bằng MFCC và K-Means
python -m src.bt2_mfcc_kmeans.run_bt2

# Bài 3: Huấn luyện HMM và đánh giá nguyên âm
python -m src.bt3_hmm_vowels.hmm_train
python -m src.bt3_hmm_vowels.hmm_predict --test_dir data/NguyenAmKiemThu-16k

# Bài 4: Huấn luyện HMM và kiểm thử 52 từ
python -m src.bt4_hmm_words.hmm_train --train_dir data/BT4_Words_Train
python -m src.bt4_hmm_words.hmm_predict --test_dir <DUONG_DAN_THU_MUC_TEST>
```

Kết quả mô hình được lưu trong `models/`; bảng số liệu và biểu đồ trong `outputs/`.
