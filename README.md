# Phân tích cảm xúc bình luận tiếng Việt

Phân loại bình luận thành **Tệ / Trung bình / Tốt** bằng TF-IDF + Logistic Regression,
kèm demo Streamlit. Dữ liệu lấy từ đánh giá Google Play (Shopee, Lazada, Tiki, ...).

## Cấu trúc thư mục

```
├── app.py                  demo Streamlit
├── requirements.txt
├── pytest.ini
├── src/                    phần lõi của mô hình
│   ├── config.py           đường dẫn dùng chung
│   ├── preprocess.py       tiền xử lý: teencode, tiếng lóng, emoji, phủ định
│   ├── train_baseline.py   huấn luyện và đánh giá mô hình
│   ├── cross_validate.py   kiểm định chéo 5 phần với nhãn tay
│   └── analyze.py          dự đoán + cảnh báo độ tin cậy + gợi ý mỉa mai
├── scripts/                các bước chuẩn bị dữ liệu
│   ├── collect_playstore.py  lấy đánh giá, đổi số sao thành nhãn
│   ├── make_test_set.py      tách tập test cho 3 thành viên gán nhãn tay
│   ├── merge_labels.py       ghép nhãn tay thành tap_test_chuan.csv
│   └── merge_train.py        gộp dữ liệu thêm vào tập train
├── data/                   file CSV (không đưa lên git, trừ sample_data.csv)
├── models/                 model_baseline.joblib
├── reports/                loi_du_doan.csv (các câu đoán sai)
└── tests/                  pytest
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
