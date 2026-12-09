import pandas as pd
import pytest
from scripts.make_train_labeling import select_for_labeling, split_members
from scripts.apply_train_labels import apply_labels


def make_train():
    rows = []
    for i in range(30):
        rows.append((f"bình thường thôi số {i}", "Trung bình"))
        rows.append((f"app rất tốt số {i}", "Tốt"))
        rows.append((f"app lỗi hoài số {i}", "Tệ"))
    rows += [(f"dùng ok nhưng hay lag số {i}", "Tốt") for i in range(10)]
    rows += [(f"tuy nhanh mà hủy đơn số {i}", "Tệ") for i in range(10)]
    return pd.DataFrame(rows, columns=["comment", "label"])


def test_select_picks_three_star_and_hedging_sentences_only():
    sel = select_for_labeling(make_train(), n_trung_binh=12, n_khac=5, seed=0)
    assert list(sel.columns) == ["id", "comment", "nhan_sao"]
    assert (sel["nhan_sao"] == "Trung bình").sum() == 12
    others = sel[sel["nhan_sao"] != "Trung bình"]
    assert len(others) == 5
    assert others["comment"].str.contains("nhưng|tuy").all()


def test_split_members_hides_old_label_and_covers_all():
    sel = select_for_labeling(make_train(), n_trung_binh=12, n_khac=5, seed=0)
    parts = split_members(sel, 3)
    assert all(list(p.columns) == ["id", "comment", "nhan_chuan"] for p in parts)
    assert sorted(pd.concat(parts)["id"]) == sorted(sel["id"])


def test_apply_labels_replaces_and_reports_changes():
    train = pd.DataFrame({"comment": ["a b c", "d e f", "g h i"],
                          "label": ["Trung bình", "Tốt", "Tệ"]})
    master = pd.DataFrame({"id": [1, 2], "comment": ["a b c", "d e f"],
                           "nhan_sao": ["Trung bình", "Tốt"]})
    filled = pd.DataFrame({"id": [1, 2], "comment": ["a b c", "d e f"],
                           "nhan_chuan": ["Tệ", "Tốt"]})
    out, stats = apply_labels(train, master, [filled])
    assert list(out["label"]) == ["Tệ", "Tốt", "Tệ"]
    assert stats["da_gan"] == 2 and stats["doi_nhan"] == 1


def test_apply_labels_rejects_blank_or_invalid():
    train = pd.DataFrame({"comment": ["a b c"], "label": ["Tệ"]})
    master = pd.DataFrame({"id": [1], "comment": ["a b c"], "nhan_sao": ["Tệ"]})
    with pytest.raises(ValueError):
        apply_labels(train, master, [pd.DataFrame({"id": [1], "comment": ["a b c"], "nhan_chuan": [""]})])
    with pytest.raises(ValueError):
        apply_labels(train, master, [pd.DataFrame({"id": [1], "comment": ["a b c"], "nhan_chuan": ["Xấu"]})])
