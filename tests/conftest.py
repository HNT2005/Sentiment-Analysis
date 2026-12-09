"""Đưa thư mục gốc dự án vào sys.path để test import được src và scripts."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
