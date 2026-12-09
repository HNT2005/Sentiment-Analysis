"""Logic của demo: dự đoán nhãn, xác suất, gợi ý mỉa mai và cảnh báo độ tin cậy."""
import re

from src.preprocess import clean_text

SARCASM_PHRASES = ["quá cơ", "nhanh ghê", "hay ghê", "giỏi ghê", "ghê nhỉ", "ghê thật"]
MIN_WORDS = 3        # dưới ngưỡng này coi là câu quá ngắn
MIN_CONFIDENCE = 0.5  # xác suất cao nhất dưới ngưỡng này coi là chưa chắc


def analyze(model, text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Bình luận trống")
    cleaned = clean_text(text)
    probs = model.predict_proba([cleaned])[0]
    prob_map = {c: float(p) for c, p in zip(model.classes_, probs)}
    label = max(prob_map, key=prob_map.get)
    hint = "emoji_mỉa_mai" in cleaned or any(p in cleaned for p in SARCASM_PHRASES)

    reasons = []
    if len(re.findall(r"\w+", text)) < MIN_WORDS:
        reasons.append("câu quá ngắn")
    if prob_map[label] < MIN_CONFIDENCE:
        reasons.append(f"xác suất cao nhất chỉ {prob_map[label]:.0%}")
    return {
        "label": label,
        "probs": prob_map,
        "sarcasm_hint": hint,
        "cleaned": cleaned,
        "low_confidence": bool(reasons),
        "reason": ", ".join(reasons),
    }
