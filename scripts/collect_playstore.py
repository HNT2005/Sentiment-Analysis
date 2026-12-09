"""Lấy đánh giá tiếng Việt từ Google Play, đổi số sao thành nhãn.

Chạy:  python -m scripts.collect_playstore
       python -m scripts.collect_playstore --per-star 150 --out data/du_lieu_playstore.csv
Chỉ lưu nội dung và nhãn, KHÔNG lưu tên người dùng.
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR

# Mở trang app trên Google Play, id nằm sau "id=" trong đường dẫn
DEFAULT_APPS = ["com.shopee.vn", "com.lazada.android", "vn.tiki.app.tikiandroid"]
MIN_WORDS = 3


def star_to_label(score: int) -> str:
    if score <= 2:
        return "Tệ"
    if score == 3:
        return "Trung bình"
    return "Tốt"


def build_dataframe(raw_reviews) -> pd.DataFrame:
    rows = []
    for r in raw_reviews:
        text = (r.get("content") or "").strip()
        if len(text.split()) < MIN_WORDS:
            continue
        rows.append({"comment": text, "label": star_to_label(int(r["score"]))})
    df = pd.DataFrame(rows, columns=["comment", "label"])
    return df.drop_duplicates(subset="comment").reset_index(drop=True)


def save_csv(df: pd.DataFrame, path: str) -> None:
    # utf-8-sig để Excel mở không lỗi font tiếng Việt
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def fetch(app_id: str, per_star: int):
    from google_play_scraper import Sort, reviews  # import muộn để test không cần mạng

    collected = []
    for star in range(1, 6):
        result, _ = reviews(app_id, lang="vi", country="vn", sort=Sort.NEWEST,
                            count=per_star, filter_score_with=star)
        collected.extend(result)
        time.sleep(1)  # nghỉ giữa các lần gọi, tránh bị chặn
    return collected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apps", nargs="+", default=DEFAULT_APPS)
    parser.add_argument("--per-star", type=int, default=100,
                        help="số đánh giá lấy cho mỗi mức sao, mỗi app")
    parser.add_argument("--out", default=str(DATA_DIR / "du_lieu_playstore.csv"))
    args = parser.parse_args()

    raw = []
    for app in args.apps:
        try:
            got = fetch(app, args.per_star)
            print(f"{app}: lấy {len(got)} đánh giá")
            raw.extend(got)
        except Exception as e:  # app sai id, mất mạng, bị chặn...
            print(f"{app}: lỗi - {e}")

    df = build_dataframe(raw)
    save_csv(df, args.out)
    print(f"\nĐã lưu {len(df)} dòng vào {args.out}")
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
