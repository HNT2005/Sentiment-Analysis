"""Logic của demo: dự đoán nhãn, xác suất và gợi ý mỉa mai."""
from preprocess import clean_text

SARCASM_PHRASES = ["quá cơ", "nhanh ghê", "hay ghê", "giỏi ghê", "ghê nhỉ", "ghê thật"]


def analyze(model, text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Bình luận trống")
    cleaned = clean_text(text)
    probs = model.predict_proba([cleaned])[0]
    prob_map = {c: float(p) for c, p in zip(model.classes_, probs)}
    label = max(prob_map, key=prob_map.get)
    hint = "emoji_mỉa_mai" in cleaned or any(p in cleaned for p in SARCASM_PHRASES)
    return {"label": label, "probs": prob_map, "sarcasm_hint": hint, "cleaned": cleaned}
