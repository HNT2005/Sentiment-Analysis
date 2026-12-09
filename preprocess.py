"""Tiền xử lý bình luận tiếng Việt: teencode, tiếng lóng, emoji."""
import re
import unicodedata

# Thêm từ mới vào đây
TEENCODE = {
    "ko": "không", "k": "không", "kh": "không", "khg": "không", "hok": "không",
    "hk": "không", "đc": "được", "dc": "được", "sp": "sản phẩm", "mn": "mọi người",
    "mng": "mọi người", "mik": "mình", "mk": "mình", "bt": "bình thường",
    "vs": "với", "j": "gì", "ntn": "như thế nào", "nv": "nhân viên",
    "cx": "cũng", "oke": "ổn", "ok": "ổn", "tks": "cảm ơn", "thanks": "cảm ơn",
}

SLANG = {
    "xịn sò": "rất tốt", "đỉnh của chóp": "rất tốt", "ưng cái bụng": "hài lòng",
    "chê nha": "không hài lòng", "toang": "hỏng",
}

EMOJI = {
    "🙂": "emoji_mỉa_mai", "🙃": "emoji_mỉa_mai",
    "😍": "emoji_tốt", "👍": "emoji_tốt", "❤": "emoji_tốt",
    "😡": "emoji_tệ", "👎": "emoji_tệ", "😞": "emoji_tệ",
}


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    for icon, label in EMOJI.items():
        text = text.replace(icon, f" {label} ")
    # "đẹppppp" -> "đẹp" (chỉ chữ cái, giữ nguyên số)
    text = re.sub(r"([^\W\d_])\1{2,}", r"\1", text)
    # tách thành từ và dấu câu
    tokens = re.findall(r"\w+|[.,!?]", text)
    text = " ".join(TEENCODE.get(t, t) for t in tokens)
    for slang, meaning in SLANG.items():
        text = re.sub(rf"(?<!\w){slang}(?!\w)", meaning, text)
    return text


if __name__ == "__main__":
    while True:
        line = input("Nhập bình luận (Enter để thoát): ")
        if not line:
            break
        print("->", clean_text(line))
