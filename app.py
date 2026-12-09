"""Demo Streamlit. Chạy:  streamlit run app.py"""
import os

import joblib
import streamlit as st

from analyze import analyze

MODEL_PATH = "model_baseline.joblib"
ICON = {"Tệ": "🔴", "Trung bình": "🟡", "Tốt": "🟢"}

st.set_page_config(page_title="Phân tích cảm xúc bình luận", page_icon="💬")
st.title("💬 Phân tích cảm xúc bình luận")
st.caption("Nhập một đánh giá tiếng Việt, mô hình sẽ phân loại: Tệ / Trung bình / Tốt.")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


if not os.path.exists(MODEL_PATH):
    st.error("Chưa có model_baseline.joblib. Hãy chạy: "
             "python train_baseline.py du_lieu_train.csv tap_test_chuan.csv")
    st.stop()

model = load_model()
text = st.text_area("Bình luận", height=120, placeholder="Ví dụ: Sp xịn sò, giao nhanh ghê 😍")

if st.button("Phân tích", type="primary"):
    try:
        result = analyze(model, text)
    except ValueError:
        st.warning("Bạn chưa nhập bình luận.")
    else:
        st.subheader(f"{ICON[result['label']]} {result['label']}")
        st.bar_chart(result["probs"])
        if result["sarcasm_hint"]:
            st.info("Có dấu hiệu mỉa mai, kết quả có thể chưa chính xác.")
        with st.expander("Văn bản sau khi chuẩn hóa"):
            st.write(result["cleaned"])
