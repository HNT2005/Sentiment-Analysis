"""Ghép nhãn tay của 3 thành viên thành tập test chuẩn.

Chạy:  python -m scripts.merge_labels
Đọc (trong data/) nhan_TV1.csv, nhan_TV2.csv, nhan_TV3.csv và tap_test_goc.csv,
tạo tap_test_chuan.csv (cột: comment, label, nhan_sao).
"""
import pandas as pd

from src.config import DATA_DIR

LABELS = ["Tệ", "Trung bình", "Tốt"]


def merge_labels(master: pd.DataFrame, filled_parts):
    filled = pd.concat(filled_parts)
    filled["nhan_chuan"] = filled["nhan_chuan"].fillna("").astype(str).str.strip()
    if (filled["nhan_chuan"] == "").any():
        raise ValueError(f"Còn {(filled['nhan_chuan'] == '').sum()} dòng chưa gán nhãn")
    bad = set(filled["nhan_chuan"]) - set(LABELS)
    if bad:
        raise ValueError(f"Nhãn không hợp lệ: {bad}. Chỉ dùng {LABELS}")
    merged = master.merge(filled[["id", "nhan_chuan"]], on="id")
    agreement = float((merged["nhan_chuan"] == merged["nhan_sao"]).mean())
    out = merged.rename(columns={"nhan_chuan": "label"})[["comment", "label", "nhan_sao"]]
    return out, agreement


def main():
    master = pd.read_csv(DATA_DIR / "tap_test_goc.csv", encoding="utf-8-sig")
    parts = [pd.read_csv(DATA_DIR / f"nhan_TV{i}.csv", encoding="utf-8-sig") for i in (1, 2, 3)]
    out, agreement = merge_labels(master, parts)
    out.to_csv(DATA_DIR / "tap_test_chuan.csv", index=False, encoding="utf-8-sig")
    print(f"Đã lưu {len(out)} dòng vào tap_test_chuan.csv")
    print(f"Nhãn tay trùng nhãn theo số sao: {agreement:.1%}")
    print(out["label"].value_counts())


if __name__ == "__main__":
    main()
