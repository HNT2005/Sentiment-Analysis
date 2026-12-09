# Sentiment Analysis – Phân loại cảm xúc bình luận tiếng Việt

Bài tập lớn môn Xử lý ngôn ngữ tự nhiên.

Nhập một đánh giá / bình luận tiếng Việt, hệ thống phân loại thành 3 mức: **Tệ**, **Trung bình**, **Tốt**.

## Tính năng

- Thu thập đánh giá tiếng Việt từ Google Play, tự đổi số sao thành nhãn
- Tiền xử lý: chuẩn hóa teencode, tiếng lóng, emoji, chữ kéo dài (ví dụ `đẹppppp` → `đẹp`)
- Mô hình baseline: TF-IDF + Logistic Regression
- Đánh giá trên tập kiểm thử có nhãn gán tay (precision, recall, F1, confusion matrix)
- Giao diện demo bằng Streamlit, kèm cảnh báo mỉa mai theo luật đơn giản

## Cấu trúc thư mục

| File | Chức năng |
|---|---|
| `preprocess.py` | Tiền xử lý văn bản (teencode, tiếng lóng, emoji) |
| `collect_playstore.py` | Lấy đánh giá từ Google Play, tạo `du_lieu_playstore.csv` |
| `make_test_set.py` | Tách tập kiểm thử và chia file để gán nhãn tay |
| `merge_labels.py` | Ghép nhãn tay thành `tap_test_chuan.csv` |
| `train_baseline.py` | Huấn luyện và đánh giá mô hình baseline |
| `analyze.py` | Logic dự đoán cho demo |
| `app.py` | Giao diện Streamlit |
| `test_*.py` | Kiểm thử tự động |
| `sample_data.csv` | 36 câu mẫu chỉ để chạy thử code, **không dùng để đánh giá** |

## Cài đặt

Yêu cầu Python 3.9 trở lên.

```bash
git clone https://github.com/HiepLC205/Sentiment-Analysis.git
cd Sentiment-Analysis
pip install pandas scikit-learn joblib pytest google-play-scraper streamlit
```

Kiểm tra cài đặt:

```bash
python -m pytest -q
```

## Hướng dẫn sử dụng

### Bước 1. Thu thập dữ liệu

```bash
python collect_playstore.py
```

Tùy chọn:

```bash
python collect_playstore.py --per-star 300 --out du_lieu_playstore.csv
python collect_playstore.py --apps com.shopee.vn com.lazada.android
```

Kết quả là file CSV hai cột `comment,label`. Số sao được đổi thành nhãn: 1–2 sao là **Tệ**, 3 sao là **Trung bình**, 4–5 sao là **Tốt**. Chương trình chỉ lưu nội dung và nhãn, không lưu tên người dùng.

### Bước 2. Tách tập kiểm thử

```bash
python make_test_set.py du_lieu_playstore.csv
```

Tạo ra `du_lieu_train.csv` (để huấn luyện), `tap_test_goc.csv` (bản gốc kèm nhãn theo số sao) và `nhan_TV1.csv`, `nhan_TV2.csv`, `nhan_TV3.csv` (để gán nhãn tay).

### Bước 3. Gán nhãn tay

Mở từng file `nhan_TV*.csv` bằng Excel và điền cột `nhan_chuan` theo **nội dung** bình luận, chỉ dùng 3 giá trị `Tệ`, `Trung bình`, `Tốt`. Lưu dưới dạng **CSV UTF-8**.

Sau đó ghép nhãn:

```bash
python merge_labels.py
```

Kết quả là `tap_test_chuan.csv` (cột `label` là nhãn gán tay, cột `nhan_sao` là nhãn theo số sao), kèm tỉ lệ trùng giữa hai loại nhãn.

### Bước 4. Huấn luyện và đánh giá

```bash
python train_baseline.py du_lieu_train.csv tap_test_chuan.csv
```

Chương trình in precision, recall, F1, confusion matrix, lưu các câu đoán sai vào `loi_du_doan.csv` và lưu mô hình vào `model_baseline.joblib`.

Nếu chỉ có một file dữ liệu, có thể chạy `python train_baseline.py du_lieu.csv` để chia train/test tự động 80/20.

### Bước 5. Chạy demo

```bash
streamlit run app.py
```

Mở trình duyệt, nhập bình luận và bấm **Phân tích**. Giao diện hiển thị nhãn dự đoán, xác suất từng nhãn và văn bản sau khi chuẩn hóa.

## Kết quả (baseline)

Huấn luyện trên `du_lieu_train.csv`, đánh giá trên 300 câu có nhãn gán tay:

| | Precision | Recall | F1 | Số câu |
|---|---|---|---|---|
| Tệ | 0.79 | 0.84 | 0.81 | 188 |
| Trung bình | 0.35 | 0.19 | 0.25 | 57 |
| Tốt | 0.61 | 0.76 | 0.68 | 55 |
| **Accuracy** | | | **0.70** | 300 |
| **Macro avg** | 0.58 | 0.60 | 0.58 | 300 |

Nhãn **Trung bình** cho kết quả thấp nhất. Nguyên nhân có thể là các đánh giá 3 sao thường chứa nhiều lời chê, và dữ liệu cho nhãn này còn ít.

## Hạn chế

- Dữ liệu là đánh giá ứng dụng trên Google Play, chưa phải bình luận từ Facebook hoặc Shopee.
- Nhãn trong tập train lấy từ số sao nên có nhiễu; tập kiểm thử được gán tay bởi một người.
- Mô hình baseline chưa tách từ tiếng Việt và chưa hiểu ngữ cảnh.
- Cảnh báo mỉa mai chỉ dựa trên luật đơn giản (emoji, một số cụm từ), không phải mô hình hiểu mỉa mai.

## Hướng phát triển

- Fine-tune PhoBERT để so sánh với baseline
- Bổ sung dữ liệu và tập kiểm thử riêng cho câu mỉa mai, teencode
- Thêm bước tách từ tiếng Việt
