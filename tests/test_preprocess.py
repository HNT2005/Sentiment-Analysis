from src.preprocess import clean_text


def test_teencode():
    assert clean_text("Sp ko đc như hình") == "sản phẩm không_được như hình"


def test_slang_phrase():
    assert clean_text("hàng xịn sò") == "hàng rất tốt"


def test_elongated_letters_but_not_numbers():
    assert clean_text("đẹppppp quá, giá 1000") == "đẹp quá , giá 1000"


def test_emoji():
    assert clean_text("giao nhanh ghê🙂") == "giao nhanh ghê emoji_mỉa_mai"


def test_link_removed():
    assert clean_text("xem https://abc.com nhé") == "xem nhé"


def test_k_after_number_kept():
    assert clean_text("giá 50k, k đáng") == "giá 50k , không_đáng"


def test_negation_joined_with_next_word():
    assert clean_text("ko tốt lắm") == "không_tốt lắm"
    assert clean_text("chưa dùng được") == "chưa_dùng được"


def test_negation_does_not_swallow_punctuation():
    assert clean_text("không, tốt") == "không , tốt"


def test_negation_at_end_is_left_alone():
    assert clean_text("dùng thấy không") == "dùng thấy không"


def test_new_slang_and_abbreviations():
    assert clean_text("đắt vl") == "đắt quá"
    assert clean_text("app nhg lag") == "app nhưng lag"
    assert clean_text("bjo ok hơn") == "bây giờ ổn hơn"


def test_xin_alone_and_negated():
    assert clean_text("app xịn") == "app tốt"
    assert clean_text("không xịn") == "không_tốt"
    assert clean_text("hàng xịn sò") == "hàng rất tốt"  # cụm dài vẫn thắng


def test_no_duplicate_keys_and_no_self_repeating_phrases():
    import ast, collections
    from pathlib import Path
    src_file = Path(__file__).resolve().parent.parent / "src" / "preprocess.py"
    tree = ast.parse(src_file.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("TEENCODE", "SLANG", "EMOJI"):
            keys = [k.value for k in node.value.keys]
            dup = [k for k, n in collections.Counter(keys).items() if n > 1]
            assert not dup, f"khóa trùng trong {node.targets[0].id}: {dup}"


def test_common_abbreviations_stay_correct():
    assert clean_text("k nhận đc hàng") == "không_nhận được hàng"
    assert clean_text("nhận đc vc") == "nhận được vc"          # vc = voucher, không đổi
    assert clean_text("giao 2 kg") == "giao 2 kg"              # kg = kilogram


def test_multiword_terms_are_not_duplicated():
    assert clean_text("chất lượng tốt") == "chất lượng tốt"
    assert clean_text("đóng gói cẩn thận") == "đóng gói cẩn thận"
    assert clean_text("khách hàng mẫu mã đẹp") == "khách hàng mẫu mã đẹp"


def test_slang_words_not_swallowed_by_teencode():
    assert clean_text("đỉnh của chóp") == "rất tốt"
    assert clean_text("sp đỉnh") == "sản phẩm tốt"
    assert clean_text("thái độ nhân viên tốt") == "thái độ nhân viên tốt"


def test_emoji_with_skin_tone_leaves_no_stray_char():
    assert clean_text("ok 👍🏻") == "ổn emoji_tốt"


if __name__ == "__main__":
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            func()
            print("OK", name)
