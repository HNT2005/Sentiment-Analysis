from preprocess import clean_text


def test_teencode():
    assert clean_text("Sp ko đc như hình") == "sản phẩm không được như hình"


def test_slang_phrase():
    assert clean_text("hàng xịn sò") == "hàng rất tốt"


def test_elongated_letters_but_not_numbers():
    assert clean_text("đẹppppp quá, giá 1000") == "đẹp quá , giá 1000"


def test_emoji():
    assert clean_text("giao nhanh ghê🙂") == "giao nhanh ghê emoji_mỉa_mai"


def test_link_removed():
    assert clean_text("xem https://abc.com nhé") == "xem nhé"


def test_k_after_number_kept():
    assert clean_text("giá 50k, k đáng") == "giá 50k , không đáng"


if __name__ == "__main__":
    for name, func in list(globals().items()):
        if name.startswith("test_"):
            func()
            print("OK", name)
