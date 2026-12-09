"""Tiền xử lý bình luận tiếng Việt: teencode, tiếng lóng, emoji.

Thứ tự trong clean_text: emoji -> rút gọn chữ kéo dài -> teencode (từng từ)
-> tiếng lóng (cụm từ) -> ghép phủ định.
Quy tắc: TEENCODE chỉ chứa viết tắt/sai chính tả của MỘT từ. Từ lóng mang sắc thái
(xịn, đỉnh, ...) và cụm nhiều chữ đặt trong SLANG, vì SLANG chạy sau TEENCODE.
"""
import re
import unicodedata

# Thêm từ mới vào đây. Mỗi khóa chỉ xuất hiện MỘT lần (khóa trùng sẽ bị đè âm thầm).
# Không map một từ thành cụm chứa chính nó (vd "chất" -> "chất lượng" làm câu bị lặp từ).
TEENCODE = {
    # Phủ định & nghi vấn
    "ko": "không", "k": "không", "kh": "không", "khg": "không", "hok": "không",
    "hk": "không", "hem": "không", "hông": "không", "hong": "không",
    "j": "gì", "jztr": "gì vậy trời", "s": "sao",
    "ntn": "như thế nào", "tnao": "thế nào", "đou": "đâu",

    # Đại từ nhân xưng
    "mn": "mọi người", "mng": "mọi người", "mik": "mình", "mk": "mình", "m": "mình",
    "t": "tôi", "tui": "tôi", "b": "bạn", "bn": "bạn", "ngta": "người ta",
    "ng": "người", "ad": "admin", "shop": "cửa hàng",
    "nv": "nhân viên", "ck": "chồng", "vk": "vợ",
    "ny": "người yêu", "nyc": "người yêu cũ", "ce": "chị em", "ae": "anh em",

    # Động từ & trạng thái phổ biến
    "đc": "được", "dc": "được", "đk": "được", "dk": "được",
    "bt": "bình thường", "bth": "bình thường", "bthg": "bình thường",
    "bít": "biết", "bik": "biết",
    "thík": "thích", "thik": "thích",
    "iu": "yêu", "gét": "ghét",
    "nt": "nhắn tin", "ib": "nhắn tin", "rep": "trả lời", "tl": "trả lời",
    "od": "đặt hàng", "order": "đặt hàng",
    "sd": "sử dụng", "hd": "hướng dẫn", "hdsd": "hướng dẫn sử dụng",
    "kt": "kiểm tra", "check": "kiểm tra",

    # Từ nối & phó từ
    "vs": "với", "cx": "cũng", "cũg": "cũng",
    "nhg": "nhưng", "nhma": "nhưng mà", "nhưg": "nhưng", "nm": "nhưng mà",
    "v": "vậy", "zậy": "vậy", "zay": "vậy", "z": "vậy",
    "r": "rồi", "rùi": "rồi", "gòy": "rồi", "òy": "rồi", "òi": "rồi", "ời": "rồi",
    "lun": "luôn", "luon": "luôn", "ln": "luôn",
    "đag": "đang", "đg": "đang", "dg": "đang",
    "nc": "nói chung", "nchung": "nói chung", "ns": "nói",
    "trog": "trong", "trg": "trong",

    # Thời gian & số lượng
    "bjo": "bây giờ", "bh": "bây giờ", "h": "giờ",
    "trc": "trước", "hnay": "hôm nay", "hqua": "hôm qua",
    "nhìu": "nhiều", "nhiu": "nhiều", "nh": "nhiều",
    "it": "ít", "xíu": "chút", "tí": "chút",
    "sl": "số lượng", "sz": "kích cỡ", "size": "kích cỡ",

    # Cảm thán, khen chê (viết tắt)
    "oke": "ổn", "ok": "ổn", "oki": "ổn", "okela": "ổn", "okie": "ổn",
    "tks": "cảm ơn", "thanks": "cảm ơn", "thank": "cảm ơn",
    "xl": "xin lỗi", "sr": "xin lỗi", "sorry": "xin lỗi",
    "vl": "quá", "vcl": "quá", "vkl": "quá", "vch": "quá",
    "đm": "tệ", "dkm": "tệ", "cc": "tệ", "cl": "tệ",  # chửi thề -> sắc thái tiêu cực
    "mlem": "ngon", "phake": "giả", "fake": "giả", "auth": "chính hãng",
    "real": "thật", "chát": "đắt", "dở": "tệ",
    "gato": "ghen tị", "auto": "tự động", "hóng": "chờ đợi",
    "toang": "hỏng", "fail": "thất bại",
    "cmt": "bình luận", "cfs": "tâm sự", "stt": "trạng thái",

    # Thương mại điện tử & sản phẩm
    "sp": "sản phẩm", "đh": "đơn hàng", "dv": "dịch vụ", "cskh": "chăm sóc khách hàng",
    "shoppe": "shopee", "shope": "shopee", "laz": "lazada",
    "tt": "tiktok", "fb": "facebook", "ig": "instagram", "zl": "zalo",
    "stk": "số tài khoản", "ckhoan": "chuyển khoản", "cod": "thanh toán khi nhận hàng",
    "dchi": "địa chỉ", "sđt": "số điện thoại", "sdt": "số điện thoại",
    "clg": "chất lượng", "bọc": "đóng gói",
}

# Từ phủ định: ghép với từ đứng ngay sau, ví dụ "không tốt" -> "không_tốt".
# (So khớp từng từ, nên không đưa cụm nhiều chữ vào đây.)
NEGATIONS = {
    "không", "chẳng", "chả", "chưa", "đừng",
}

# Chạy theo thứ tự: cụm dài đặt TRƯỚC từ ngắn ("xịn sò" trước "xịn").
SLANG = {
    # 1. Khen ngợi
    "xịn sò": "rất tốt", "xịn xò": "rất tốt", "xịn": "tốt",
    "đỉnh của chóp": "rất tốt", "đỉnh": "tốt",
    "hết nước chấm": "rất tốt", "hết sảy": "rất tốt",
    "mười điểm": "rất tốt", "10 điểm": "rất tốt", "không có nhưng": "rất tốt",
    "đáng đồng tiền": "xứng đáng", "đáng tiền": "xứng đáng",
    "ưng cái bụng": "hài lòng", "ưng ý": "hài lòng", "ưng": "thích",
    "u mê": "rất thích", "nghiện": "rất thích",
    "nhức nách": "rất ngon", "bá cháy": "rất tốt",
    "chân ái": "rất phù hợp", "cứu tinh": "rất hữu ích",
    "mướt rượt": "mượt mà", "mịn màng": "mịn",
    "nhiệt tình": "tốt", "có tâm": "chu đáo", "dễ thương": "thân thiện",

    # 2. Chê bai
    "chê nha": "không hài lòng", "xin chê": "không hài lòng", "chê": "không thích",
    "quay xe": "hối hận", "xe quay đầu": "hối hận",
    "nát": "hỏng", "banh chành": "hỏng", "tạch": "hỏng",
    "phèn": "xấu", "giả trân": "giả tạo", "pha ke": "giả",
    "xu cà na": "xui xẻo", "ố dề": "lố lăng", "cringe": "khó chịu",
    "lùa gà": "lừa đảo", "treo đầu dê bán thịt chó": "lừa đảo", "bịp": "lừa đảo",
    "cắt cổ": "rất đắt", "ngáo giá": "quá đắt",
    "tụt mood": "mất hứng", "mất hứng": "chán", "nhạt nhẽo": "chán",
    "cạn lời": "thất vọng", "hết cứu": "thất vọng", "bó tay": "thất vọng",
    "rùa bò": "rất chậm", "lề mề": "chậm", "ngâm đơn": "giao chậm",
    "lồi lõm": "kém chất lượng", "ọp ẹp": "kém chất lượng",
    "dính phốt": "tai tiếng", "bóc phốt": "tố cáo",

    # 3. Trung lập / sắc thái khác
    "tạm ổn": "bình thường", "cũng được": "bình thường", "tàm tạm": "bình thường",
    "hên xui": "không chắc chắn", "may rủi": "không chắc chắn",
    "cháy hàng": "hết hàng", "bay màu": "biến mất",
    "chốt đơn": "mua hàng", "bom hàng": "hủy đơn", "bùng hàng": "hủy đơn",
    "flex": "khoe khoang", "ảo ma canada": "khó tin", "ảo ma": "khó tin",
    "over hợp": "rất hợp",
}

EMOJI = {
    # 1. Tích cực / hài lòng / yêu thích
    "😍": "emoji_tốt", "🥰": "emoji_tốt", "😘": "emoji_tốt", "🤩": "emoji_tốt",
    "❤️": "emoji_tốt", "❤": "emoji_tốt", "🧡": "emoji_tốt", "💛": "emoji_tốt",
    "💚": "emoji_tốt", "💙": "emoji_tốt", "💜": "emoji_tốt", "💖": "emoji_tốt",
    "💗": "emoji_tốt", "💓": "emoji_tốt", "💕": "emoji_tốt", "💞": "emoji_tốt",
    "👍": "emoji_tốt", "👍🏻": "emoji_tốt", "👌": "emoji_tốt", "👏": "emoji_tốt",
    "🙌": "emoji_tốt", "💯": "emoji_tốt", "🔥": "emoji_tốt", "⭐": "emoji_tốt",
    "🌟": "emoji_tốt", "✨": "emoji_tốt", "🎉": "emoji_tốt", "🥳": "emoji_tốt",
    "😊": "emoji_tốt", "😁": "emoji_tốt", "😄": "emoji_tốt", "😃": "emoji_tốt",
    "🤗": "emoji_tốt", "🫶": "emoji_tốt", "🫰": "emoji_tốt",

    # 2. Mỉa mai / cười trừ / cạn lời
    "🙂": "emoji_mỉa_mai", "🙃": "emoji_mỉa_mai",
    "😏": "emoji_mỉa_mai", "😒": "emoji_mỉa_mai", "🙄": "emoji_mỉa_mai",
    "🤡": "emoji_mỉa_mai", "🗿": "emoji_mỉa_mai", "💀": "emoji_mỉa_mai",
    "😅": "emoji_ngượng", "😬": "emoji_ngượng", "🥲": "emoji_ngượng",

    # 3. Tiêu cực / giận dữ / thất vọng / khóc
    "😡": "emoji_tệ", "🤬": "emoji_tệ", "😠": "emoji_tệ", "😤": "emoji_tệ",
    "👎": "emoji_tệ", "👎🏻": "emoji_tệ", "💩": "emoji_tệ", "💔": "emoji_tệ",
    "😞": "emoji_tệ", "😔": "emoji_tệ", "😟": "emoji_tệ", "😕": "emoji_tệ",
    "🙁": "emoji_tệ", "☹️": "emoji_tệ", "☹": "emoji_tệ",
    "😭": "emoji_tệ", "😢": "emoji_tệ", "😥": "emoji_tệ", "😰": "emoji_tệ",
    "😩": "emoji_tệ", "😫": "emoji_tệ", "😖": "emoji_tệ", "😣": "emoji_tệ",
    "🤮": "emoji_tệ", "🤢": "emoji_tệ", "😵": "emoji_tệ", "🤦": "emoji_tệ",
    "🤦‍♀️": "emoji_tệ", "🤦‍♂️": "emoji_tệ", "🤷": "emoji_tệ",

    # 4. Cười lớn / hài hước
    "😂": "emoji_cười", "🤣": "emoji_cười", "😆": "emoji_cười", "😹": "emoji_cười",

    # 5. Ngạc nhiên / hoang mang / suy nghĩ / cảm ơn
    "😱": "emoji_sốc", "😲": "emoji_sốc", "😮": "emoji_sốc", "🤯": "emoji_sốc",
    "🤔": "emoji_nghi_ngờ", "🤨": "emoji_nghi_ngờ", "🧐": "emoji_nghi_ngờ",
    "🙏": "emoji_cảm_ơn", "🙏🏻": "emoji_cảm_ơn",
}
# Thay biểu tượng dài trước (👍🏻 trước 👍, ❤️ trước ❤) để không sót ký tự thừa.
_EMOJI_ORDER = sorted(EMOJI, key=len, reverse=True)


def join_negation(text: str) -> str:
    tokens = text.split()
    out, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if tok in NEGATIONS and nxt and re.fullmatch(r"\w+", nxt) and nxt not in NEGATIONS:
            out.append(f"{tok}_{nxt}")
            i += 2
        else:
            out.append(tok)
            i += 1
    return " ".join(out)


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    for icon in _EMOJI_ORDER:
        text = text.replace(icon, f" {EMOJI[icon]} ")
    # "đẹppppp" -> "đẹp" (chỉ chữ cái, giữ nguyên số)
    text = re.sub(r"([^\W\d_])\1{2,}", r"\1", text)
    # tách thành từ và dấu câu
    tokens = re.findall(r"\w+|[.,!?]", text)
    text = " ".join(TEENCODE.get(t, t) for t in tokens)
    for slang, meaning in SLANG.items():
        text = re.sub(rf"(?<!\w){re.escape(slang)}(?!\w)", meaning, text)
    return join_negation(text)


if __name__ == "__main__":  # python -m src.preprocess
    while True:
        line = input("Nhập bình luận (Enter để thoát): ")
        if not line:
            break
        print("->", clean_text(line))
