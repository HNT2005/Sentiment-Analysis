"""Đường dẫn dùng chung cho cả dự án.

Mọi đường dẫn tính từ thư mục gốc dự án nên chạy lệnh từ đâu cũng được.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

MODEL_PATH = MODELS_DIR / "model_baseline.joblib"
ERRORS_PATH = REPORTS_DIR / "loi_du_doan.csv"


def resolve_data(name) -> Path:
    """Cho phép gõ tên file ngắn: 'du_lieu_train.csv' -> data/du_lieu_train.csv.

    Nếu đường dẫn đã tồn tại (tuyệt đối hoặc tương đối) thì dùng nguyên.
    """
    p = Path(name)
    return p if p.exists() else DATA_DIR / p
