# Phân tích cảm xúc bình luận tiếng Việt

Phân loại bình luận thành **Tệ / Trung bình / Tốt** bằng TF-IDF + Logistic Regression,
kèm demo Streamlit. Dữ liệu lấy từ đánh giá Google Play (Shopee, Lazada, Tiki, ...).

## Cấu trúc thư mục

```
Sentiment-Analysis/
├── src/                        # Mã nguồn chính của hệ thống
│   ├── preprocess.py           # Tiền xử lý văn bản, chuẩn hóa từ điển (teencode, phủ định, emoji)
│   ├── train_baseline.py       # Huấn luyện mô hình phân loại và lưu trọng số
│   ├── tune_threshold.py       # Tinh chỉnh ngưỡng (multiplier k) tối ưu Macro-F1 cho lớp Trung bình
│   ├── analyze.py              # Phân tích lỗi dự đoán và xuất thống kê đánh giá
│   └── app.py                  # Ứng dụng giao diện kiểm thử dự đoán cảm xúc trực tiếp
├── scripts/                    # Các script xử lý dữ liệu và hỗ trợ gán nhãn
│   ├── collect_playstore.py    # Thu thập bình luận người dùng từ Google Play Store
│   ├── merge_labels.py         # Tổng hợp kết quả gán nhãn chéo từ các thành viên
│   ├── make_test_set.py        # Tạo tập kiểm thử chuẩn từ dữ liệu gốc
│   ├── make_train_labeling.py  # Chuẩn bị dữ liệu phục vụ gán nhãn tập huấn luyện
│   └── apply_train_labels.py   # Áp dụng nhãn đã chuẩn hóa tạo dữ liệu huấn luyện sạch
├── data/                       # Dữ liệu thô, dữ liệu gán nhãn và các tập train/test
│   ├── du_lieu_playstore.csv   # Dữ liệu thô thu thập từ Google Play Store
│   ├── du_lieu_train_sach.csv  # Tập dữ liệu huấn luyện đã làm sạch và chuẩn hóa nhãn
│   └── tap_test_chuan.csv      # Tập dữ liệu kiểm thử chuẩn
├── models/                     # Thư mục lưu trữ mô hình đã huấn luyện
│   └── model_baseline.joblib   # Trọng số mô hình đã huấn luyện
├── reports/                    # Báo cáo kết quả phân tích lỗi và đánh giá mô hình
│   └── loi_du_doan.csv         # Danh sách các mẫu bị mô hình dự đoán nhầm
└── tests/                      # Bộ kiểm thử đơn vị (Unit tests) cho toàn bộ pipeline
    ├── test_preprocess.py
    ├── test_baseline.py
    ├── test_merge_train_cli.py
    ├── test_train_labeling.py
    └── test_tune_threshold.py
```

## Cài đặt

```
pip install -r requirements.txt
```

## Cách chạy

Chạy mọi lệnh từ thư mục gốc dự án. Tên file CSV ngắn được hiểu là file trong `data/`.

| Bước | Lệnh |
|---|---|
| 1. Lấy dữ liệu | `python -m scripts.collect_playstore` |
| 2. Tách tập test và chia nhãn tay | `python -m scripts.make_test_set du_lieu_playstore.csv` |
| 3. Ghép nhãn tay (sau khi 3 người điền xong `nhan_TV*.csv`) | `python -m scripts.merge_labels` |
| 4. Gộp dữ liệu thêm vào train (đặt `du_lieu_them.csv` vào `data/`) | `python -m scripts.merge_train` |
| 5. Train và chấm trên tập test | `python -m src.train_baseline du_lieu_train_moi.csv tap_test_chuan.csv` |
| 6. Kiểm định chéo với nhãn tay (số cuối là trọng số nhãn tay) | `python -m src.cross_validate du_lieu_train_moi.csv tap_test_chuan.csv 5` |
| 7. Chạy demo | `streamlit run app.py` |
| Chạy test | `pytest` |
| Thử riêng tiền xử lý | `python -m src.preprocess` |

## Lưu ý

- Bước 5 ghi đè `models/model_baseline.joblib` và `reports/loi_du_doan.csv`. Demo dùng model này,
  nên bước cuối cùng trước khi demo nên là train trên `du_lieu_train_moi.csv`.
- Bước 5 chỉ học từ nhãn theo số sao. Kiểm định chéo (bước 6) mới cho thấy tác dụng của việc học thêm nhãn tay.
- Kết quả của kiểm định chéo và của 300 câu test cố định là hai cách đánh giá khác nhau, không so trực tiếp.
- Thêm từ teencode hoặc tiếng lóng vào `src/preprocess.py`, mỗi khóa chỉ được xuất hiện một lần,
  và nên chạy `pytest` sau khi sửa (có test kiểm tra khóa trùng).

  # Vietnamese App Review Sentiment Analysis

Hệ thống phân tích cảm xúc (Sentiment Analysis) bình luận đánh giá ứng dụng tiếng Việt trên Google Play Store, phân loại văn bản thành 3 mức độ cảm xúc: **Tệ**, **Trung bình** và **Tốt**.

## Tổng quan dự án

Dự án xây dựng quy trình xử lý bài toán phân tích cảm xúc văn bản tiếng Việt từ khâu thu thập dữ liệu, tiền xử lý chuyên sâu (chuẩn hóa teencode, từ lóng, từ phủ định, xử lý biểu tượng cảm xúc và tách từ tiếng Việt), chuẩn hóa gán nhãn chéo, huấn luyện mô hình học máy cho đến tối ưu ngưỡng phân loại (Threshold Tuning) nhằm cải thiện độ nhận diện cho lớp **Trung bình** vốn thường bị mất cân bằng và nhập nhằng về ngữ nghĩa.

## Cấu trúc thư mục

```text
Sentiment-Analysis/
├── src/                        # Mã nguồn chính của hệ thống
│   ├── preprocess.py           # Tiền xử lý văn bản, chuẩn hóa từ điển (teencode, phủ định, emoji)
│   ├── train_baseline.py       # Huấn luyện mô hình phân loại và lưu trọng số
│   ├── tune_threshold.py       # Tinh chỉnh ngưỡng (multiplier k) tối ưu Macro-F1 cho lớp Trung bình
│   ├── analyze.py              # Phân tích lỗi dự đoán và xuất thống kê đánh giá
│   └── app.py                  # Ứng dụng giao diện kiểm thử dự đoán cảm xúc trực tiếp
├── scripts/                    # Các script xử lý dữ liệu và hỗ trợ gán nhãn
│   ├── collect_playstore.py    # Thu thập bình luận người dùng từ Google Play Store
│   ├── merge_labels.py         # Tổng hợp kết quả gán nhãn chéo từ các thành viên
│   ├── make_test_set.py        # Tạo tập kiểm thử chuẩn từ dữ liệu gốc
│   ├── make_train_labeling.py  # Chuẩn bị dữ liệu phục vụ gán nhãn tập huấn luyện
│   └── apply_train_labels.py   # Áp dụng nhãn đã chuẩn hóa tạo dữ liệu huấn luyện sạch
├── data/                       # Dữ liệu thô, dữ liệu gán nhãn và các tập train/test
│   ├── du_lieu_playstore.csv   # Dữ liệu thô thu thập từ Google Play Store
│   ├── du_lieu_train_sach.csv  # Tập dữ liệu huấn luyện đã làm sạch và chuẩn hóa nhãn
│   └── tap_test_chuan.csv      # Tập dữ liệu kiểm thử chuẩn
├── models/                     # Thư mục lưu trữ mô hình đã huấn luyện
│   └── model_baseline.joblib   # Trọng số mô hình đã huấn luyện
├── reports/                    # Báo cáo kết quả phân tích lỗi và đánh giá mô hình
│   └── loi_du_doan.csv         # Danh sách các mẫu bị mô hình dự đoán nhầm
└── tests/                      # Bộ kiểm thử đơn vị (Unit tests) cho toàn bộ pipeline
    ├── test_preprocess.py
    ├── test_baseline.py
    ├── test_merge_train_cli.py
    ├── test_train_labeling.py
    └── test_tune_threshold.py
```

## Hướng dẫn cài đặt và sử dụng

### Bước 1: Tải dự án và cài đặt môi trường

1. **Clone repository về máy:**
   ```bash
   git clone https://github.com/HiepLC205/Sentiment-Analysis.git
   cd Sentiment-Analysis
   ```

2. **Khởi tạo môi trường và cài đặt thư viện:**
   ```bash
   conda create -n sentiment python=3.10 -y
   conda activate sentiment
   pip install pandas numpy scikit-learn joblib underthesea google-play-scraper streamlit pytest
   ```

---

### Bước 2: Chạy quy trình huấn luyện và tối ưu ngưỡng

Chạy các lệnh sau từ thư mục gốc của dự án (`Sentiment-Analysis/`):

1. **Huấn luyện mô hình trên tập dữ liệu sạch:**
   ```bash
   python -m src.train_baseline
   ```

2. **Tối ưu ngưỡng phân loại cho lớp Trung bình (Threshold Tuning):**
   Chạy kiểm thử chéo (5-fold) để tìm hệ số nhân `k` tối ưu cho xác suất lớp **Trung bình**:
   ```bash
   python -m src.tune_threshold 5
   ```
   *(Tham số `5` tương ứng với số fold kiểm thử chéo; hệ số đề xuất mặc định cho demo là `k = 1.5`).*

3. **Phân tích lỗi dự đoán:**
   ```bash
   python -m src.analyze
   ```

---

### Bước 3: Chạy ứng dụng demo kiểm thử trực tiếp

Khởi chạy giao diện để nhập bình luận tiếng Việt và kiểm tra khả năng phân loại cảm xúc của mô hình:

* **Chạy với Streamlit:**
  ```bash
  streamlit run src/app.py
  ```
* *(Hoặc `python src/app.py` nếu chạy qua giao diện dòng lệnh/web framework tương ứng).*

---

### Bước 4: Chạy kiểm thử tự động (Unit Tests)

Kiểm tra toàn bộ tính toàn vẹn của pipeline tiền xử lý, gán nhãn và tinh chỉnh ngưỡng:
```bash
pytest
```

## Kết quả thực nghiệm

Đánh giá mô hình trên tập dữ liệu huấn luyện sạch (`du_lieu_train_sach.csv`) và tập kiểm thử chuẩn (`tap_test_chuan.csv`) trước và sau khi áp dụng tinh chỉnh ngưỡng cho lớp **Trung bình** (với hệ số nhân `k = 1.5`):

| Chỉ số đánh giá | Trước tinh chỉnh (Baseline) | Sau tinh chỉnh (`k = 1.5`) | Mức cải thiện |
| :--- | :---: | :---: | :---: |
| **Macro F1-Score** | `0.696` | **`0.716`** | `+0.020` |
| **F1-Score (Trung bình)** | `0.427` | **`0.500`** | `+0.073` |
| **Recall (Trung bình)** | `0.333` | **`0.526`** | `+0.193` |
| **F1-Score (Tệ)** | `0.874` | `0.858` | `-0.016` |
| **Accuracy tổng thể** | `0.790` | `0.773` | `-0.017` |

**Nhận xét:** Việc điều chỉnh ngưỡng xác suất cho lớp **Trung bình** giúp tăng đáng kể khả năng phát hiện các đánh giá trung tính/lưỡng lự (Recall tăng gần 20%), kéo chỉ số cân bằng tổng thể **Macro-F1** tăng lên `0.716`.

## Thành viên thực hiện

* **Trương Ngọc Hiệp** – [HiepLC205](https://github.com/HiepLC205)
