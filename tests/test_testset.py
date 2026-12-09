import pandas as pd
import pytest
from scripts.make_test_set import split_test_train, assign_to_members
from scripts.merge_labels import merge_labels


def make_df():
    rows = []
    for label in ["Tệ", "Trung bình", "Tốt"]:
        for i in range(20):
            rows.append({"comment": f"câu {label} số {i} khá dài đủ chữ", "label": label})
    return pd.DataFrame(rows)


def test_split_is_balanced_and_disjoint():
    test, train = split_test_train(make_df(), per_label=6, seed=0)
    assert test["nhan_sao"].value_counts().to_dict() == {"Tệ": 6, "Trung bình": 6, "Tốt": 6}
    assert set(test["comment"]).isdisjoint(set(train["comment"]))
    assert len(train) == 60 - 18


def test_split_handles_shortage():
    df = make_df().iloc[:44]  # nhãn Tốt chỉ còn 4 câu
    test, _ = split_test_train(df, per_label=10, seed=0)
    assert (test["nhan_sao"] == "Tốt").sum() == 4


def test_member_files_hide_star_label_and_cover_everything():
    test, _ = split_test_train(make_df(), per_label=6, seed=0)
    parts = assign_to_members(test, 3)
    assert len(parts) == 3
    assert all(list(p.columns) == ["id", "comment", "nhan_chuan"] for p in parts)
    assert sorted(pd.concat(parts)["id"]) == sorted(test["id"])


def test_merge_rejects_blank_or_invalid_labels():
    master = pd.DataFrame({"id": [1, 2], "comment": ["a b c", "d e f"], "nhan_sao": ["Tốt", "Tệ"]})
    blank = pd.DataFrame({"id": [1, 2], "comment": ["a b c", "d e f"], "nhan_chuan": ["Tốt", ""]})
    with pytest.raises(ValueError):
        merge_labels(master, [blank])
    wrong = blank.assign(nhan_chuan=["Tốt", "Xấu"])
    with pytest.raises(ValueError):
        merge_labels(master, [wrong])


def test_merge_reports_agreement():
    master = pd.DataFrame({"id": [1, 2], "comment": ["a b c", "d e f"], "nhan_sao": ["Tốt", "Tệ"]})
    filled = pd.DataFrame({"id": [1, 2], "comment": ["a b c", "d e f"],
                           "nhan_chuan": ["Tốt", "Trung bình"]})
    out, agreement = merge_labels(master, [filled])
    assert list(out.columns) == ["comment", "label", "nhan_sao"]
    assert agreement == 0.5
