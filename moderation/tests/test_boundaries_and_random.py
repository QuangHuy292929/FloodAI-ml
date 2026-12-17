"""Giá trị biên và kiểm thử ngẫu nhiên (hạt giống cố định) cho các mô-đun kiểm duyệt."""
import random
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import moderate  # noqa: E402
from features import hand_features, normalize  # noqa: E402
from spam_rules import _fold, spam_score  # noqa: E402
from verify_rules import verify_score  # noqa: E402

SEED = 20261218
ALPHABET = list("abcdefghijklmnopqrstuvwxyz0123456789 .,!?:;-_/\\\"'()[]{}@#$%^&*+=<>~|\n\t") + list(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđĐ") + ["😀", "🔥", "\u0301", "\u0000", "٣", "中", "ß", "İ"]


def rand_text(rng, max_len=300):
    return "".join(rng.choice(ALPHABET) for _ in range(rng.randint(0, max_len)))


# ---------- biên: features ----------
@pytest.mark.parametrize("text,expected", [
    ("aaa", "aaa"),            # 3 ký tự giống nhau: giữ nguyên
    ("aaaa", "aa"),            # 4 ký tự: rút về 2
    ("aaaaa", "aa"),
    ("  a   b \n\t c ", "a b c"),
    ("", ""),
    ("ABC", "abc"),
])
def test_normalize_boundary_cases(text, expected):
    assert normalize(text) == expected


def test_normalize_composes_decomposed_vietnamese_to_nfc():
    decomposed = unicodedata.normalize("NFD", "Đà Nẵng ờ")
    assert normalize(decomposed) == unicodedata.normalize("NFC", "đà nẵng ờ")


def test_normalize_accepts_none_and_numbers():
    assert normalize(None) == "none"  # str(None): hành vi hiện tại, ghi lại để không đổi âm thầm
    assert normalize(123) == "123"


@pytest.mark.parametrize("text", ["", " ", "x", "x" * 100000], ids=["rong", "dau-cach", "mot-ky-tu", "100k-ky-tu"])
def test_hand_features_shape_and_range_at_extreme_lengths(text):
    m = hand_features([text]).toarray()
    assert m.shape == (1, 7) and np.isfinite(m).all() and (m >= 0).all() and (m <= 2.0).all()


def test_hand_features_length_feature_saturates_at_2000_characters():
    a = hand_features(["x" * 2000]).toarray()[0, 4]
    b = hand_features(["x" * 5000]).toarray()[0, 4]
    assert a == b == 1.0 and hand_features(["x" * 1999]).toarray()[0, 4] < 1.0


def test_short_text_flag_flips_between_11_and_12_characters():
    f = lambda n: hand_features(["x" * n]).toarray()[0, 6]
    assert f(11) == 1.0 and f(12) == 0.0


# ---------- biên: spam_rules ----------
def test_fold_removes_diacritics_and_maps_d():
    assert _fold("Mưa Lớn Đà Nẵng") == "mua lon da nang"


@pytest.mark.parametrize("text", ["", None, "   "])
def test_spam_score_empty_inputs(text):
    assert spam_score(text) == (0.0, [])


def test_repeated_character_run_boundary_is_four():
    assert spam_score("aaa bbb ccc")[0] == 0.0      # chuỗi 3 ký tự không tính
    assert spam_score("aaaa")[0] == 0.0             # một chuỗi: chưa đủ (cần >= 2 chuỗi)
    assert spam_score("aaaa bbbb")[0] == pytest.approx(0.3)   # 2 chuỗi: 0.3
    assert spam_score("aaaa bbbb cccc dddd")[0] == pytest.approx(0.55)  # >= 4 chuỗi: 0.55


def test_advertising_keyword_hits_are_capped_at_three():
    hits = ["vay tien", "lai suat", "cho vay", "no xau", "kiem tien"]
    scores = [spam_score(" ".join(hits[:n]))[0] for n in range(1, 6)]
    assert scores[0] == pytest.approx(0.22) and scores[1] == pytest.approx(0.44) and scores[2] == pytest.approx(0.66)
    assert scores[3] == scores[4] == pytest.approx(0.66)


def test_phone_number_counts_only_together_with_advertising():
    assert spam_score("Cần cứu hộ gọi 0905 111 222")[0] == 0.0
    assert spam_score("inbox gọi 0905 111 222")[0] > spam_score("inbox")[0]


def test_uppercase_ratio_boundary_needs_12_letters_and_over_70_percent():
    assert spam_score("ABCDEFGHIJK")[0] == 0.0                 # 11 chữ cái
    assert spam_score("ABCDEFGHIJKL")[0] == pytest.approx(0.15)  # 12 chữ cái, 100% hoa
    assert spam_score("ABCDEFGHijklmnop")[0] == 0.0            # 50% hoa


def test_word_repetition_boundary_needs_8_words_and_unique_ratio_below_045():
    assert spam_score("xin chao xin chao xin chao xin")[0] == 0.0   # 7 từ
    assert spam_score("xin chao xin chao xin chao xin chao")[0] == pytest.approx(0.25)  # 8 từ, 2/8 duy nhất


def test_spam_score_is_capped_at_one():
    assert spam_score("vay tien lai suat cho vay inbox zalo www.x.com 0905123456 AAAAAAAAAAAAAA aaaa bbbb cccc dddd")[0] == 1.0


# ---------- biên: verify_rules ----------
def test_verify_level_thresholds_035_and_060():
    # truyền miệng 0.30 -> LOW; + phóng đại 0.15 = 0.45 -> MEDIUM
    assert verify_score("nghe nói thế")["level"] == "LOW"
    assert verify_score("nghe nói hàng trăm người")["level"] == "MEDIUM"
    assert verify_score("chia sẻ gấp")["level"] == "MEDIUM"        # đúng 0.35
    assert verify_score("chia sẻ gấp nghe nói")["level"] == "HIGH"  # 0.65 >= 0.60


def test_two_sensitive_terms_are_the_cap_for_that_signal():
    one = verify_score("vỡ đập")["score"]; two = verify_score("vỡ đập chết người")["score"]
    three = verify_score("vỡ đập chết người mất tích")["score"]
    assert one == pytest.approx(0.15) and two == pytest.approx(0.30) and three == pytest.approx(0.30)


def test_source_only_subtracts_when_there_is_something_to_subtract_and_never_below_zero():
    assert verify_score("theo thông báo của UBND")["score"] == 0.0
    assert verify_score("vỡ đập theo UBND")["score"] == 0.0   # 0.15 - 0.35 -> kẹp ở 0
    assert verify_score("")["level"] == "LOW" and verify_score(None)["score"] == 0.0


def test_shouting_bonus_needs_three_exclamation_marks_and_70_percent_caps():
    base = "NƯỚC ĐANG LÊN RẤT NHANH"
    assert verify_score(base + "!!")["score"] == 0.0 and verify_score(base + "!!!")["score"] == pytest.approx(0.05)


# ---------- biên: Moderator (ngưỡng quyết định) ----------
class Stub(moderate.Moderator):
    def __init__(self, toxic=0.0, abusive=0.0):
        self.models, self.unreliable = {"toxic": None, "abusive": None}, None
        self._s = {"toxic": toxic, "abusive": abusive}

    def _score(self, name, text):
        return self._s[name]


@pytest.mark.parametrize("abusive,expected", [(0.8999, "LIKELY_OK"), (0.90, "REVIEW"), (0.9699, "REVIEW"), (0.97, "REVIEW_HIGH")])
def test_abusive_thresholds_are_inclusive(abusive, expected):
    assert Stub(abusive=abusive).assess("văn bản")["suggestion"] == expected


@pytest.mark.parametrize("toxic,expected", [(0.4999, "LIKELY_OK"), (0.50, "REVIEW"), (0.8999, "REVIEW"), (0.90, "REVIEW_HIGH")])
def test_toxic_thresholds_are_inclusive(toxic, expected):
    assert Stub(toxic=toxic).assess("văn bản")["suggestion"] == expected


def test_spam_thresholds_are_inclusive(monkeypatch):
    for value, expected in [(0.4999, "LIKELY_OK"), (0.5, "REVIEW"), (0.7999, "REVIEW"), (0.8, "REVIEW_HIGH")]:
        monkeypatch.setattr(moderate, "spam_score", lambda t, v=value: (v, ["x"]))
        assert Stub().assess("văn bản")["suggestion"] == expected


def test_highest_level_wins_when_several_models_fire(monkeypatch):
    monkeypatch.setattr(moderate, "spam_score", lambda t: (0.55, []))
    r = Stub(toxic=0.95, abusive=0.2).assess("văn bản")
    assert r["suggestion"] == "REVIEW_HIGH" and len(r["reasons"]) == 1


@pytest.mark.parametrize("text", [None, "", "   ", "\n\t "])
def test_blank_input_is_likely_ok_and_never_scores(text):
    r = Stub(abusive=1.0, toxic=1.0).assess(text)
    assert r["suggestion"] == "LIKELY_OK" and r["scores"] == {"toxic": 0.0, "abusive": 0.0, "spam": 0.0}


# ---------- biên: service ----------
@pytest.fixture(scope="module")
def client():
    if not (Path(__file__).resolve().parents[1] / "model" / "abusive.joblib").exists():
        pytest.skip("Chưa huấn luyện mô hình")
    from fastapi.testclient import TestClient
    from service import app
    return TestClient(app)


@pytest.mark.parametrize("length,status", [(0, 200), (1, 200), (9999, 200), (10000, 200), (10001, 422)])
def test_service_text_length_boundary_is_10000(client, length, status):
    assert client.post("/moderate", json={"text": "a" * length}).status_code == status


@pytest.mark.parametrize("payload,status", [({}, 200), ({"text": None}, 422), ({"text": 5}, 422), ({"text": "x", "extra": 1}, 200)])
def test_service_payload_shape_boundaries(client, payload, status):
    assert client.post("/moderate", json=payload).status_code == status


# ---------- ngẫu nhiên (hạt giống cố định) ----------
def test_random_normalize_is_idempotent_and_nfc():
    rng = random.Random(SEED)
    for _ in range(1500):
        t = normalize(rand_text(rng))
        assert normalize(t) == t and unicodedata.is_normalized("NFC", t) and t == t.strip()


def test_random_rule_scores_are_bounded_deterministic_and_never_raise():
    rng = random.Random(SEED + 1)
    for _ in range(2000):
        t = rand_text(rng)
        s1, sig = spam_score(t); v = verify_score(t)
        assert 0.0 <= s1 <= 1.0 and spam_score(t) == (s1, sig)
        assert 0.0 <= v["score"] <= 1.0 and v["level"] in ("LOW", "MEDIUM", "HIGH") and v == verify_score(t)
        assert (v["level"] == "HIGH") == (v["score"] >= 0.6) and (v["level"] != "LOW") == (v["score"] >= 0.35)


def test_random_hand_features_are_finite_and_nonnegative():
    rng = random.Random(SEED + 2)
    texts = [rand_text(rng, 500) for _ in range(500)]
    m = hand_features(texts).toarray()
    assert m.shape == (500, 7) and np.isfinite(m).all() and (m >= 0).all()


def test_random_trailing_source_never_raises_verification_score():
    rng = random.Random(SEED + 3)
    for _ in range(1500):
        t = rand_text(rng, 120)
        assert verify_score(t + " theo thông báo của UBND")["score"] <= verify_score(t)["score"] + 1e-9


@pytest.fixture(scope="module")
def real_moderator():
    model_dir = Path(__file__).resolve().parents[1] / "model"
    if not (model_dir / "abusive.joblib").exists():
        pytest.skip("Chưa huấn luyện mô hình")
    return moderate.Moderator(model_dir)


def test_random_inputs_never_break_the_real_moderator(real_moderator):
    rng = random.Random(SEED + 4)
    for i in range(300):
        text = rand_text(rng, 1200) if i % 10 else "x" * rng.randint(9000, 20000)
        r = real_moderator.assess(text)
        assert r["suggestion"] in ("LIKELY_OK", "REVIEW", "REVIEW_HIGH")
        assert set(r["scores"]) == {"toxic", "abusive", "spam"} and all(0.0 <= v <= 1.0 for v in r["scores"].values())
        assert r["verification"]["level"] in ("LOW", "MEDIUM", "HIGH") and isinstance(r["reasons"], list)
        if r["suggestion"] == "LIKELY_OK":
            assert r["reasons"] == []


def test_random_unicode_noise_is_scored_consistently(real_moderator):
    rng = random.Random(SEED + 5)
    for _ in range(100):
        t = rand_text(rng, 200)
        assert real_moderator.assess(t) == real_moderator.assess(t)


# ---------- bổ sung sau kiểm thử đột biến (các chỗ test trước còn hở) ----------
def test_repeat_run_count_boundary_three_runs_is_weaker_than_four():
    assert spam_score("aaaa bbbb cccc")[0] == pytest.approx(0.3)        # 3 chuỗi: mức "ký tự lặp"
    assert spam_score("aaaa bbbb cccc dddd")[0] == pytest.approx(0.55)  # 4 chuỗi: mức "nhiều chuỗi"


@pytest.mark.parametrize("upper,total,bonus", [(8, 12, 0.0), (14, 20, 0.0), (11, 15, 0.15), (9, 12, 0.15)])
def test_uppercase_ratio_must_be_strictly_above_70_percent(upper, total, bonus):
    letters = "abcdefghijklmnopqrstuvwxyz"[:total]  # chữ cái khác nhau để không kích hoạt luật ký tự lặp
    text = letters[:upper].upper() + letters[upper:]
    assert spam_score(text)[0] == pytest.approx(bonus)


def test_unique_word_ratio_must_be_strictly_below_045():
    def text(unique):  # 20 từ, `unique` từ khác nhau
        return " ".join([f"w{i}" for i in range(unique)] + ["w0"] * (20 - unique))
    assert spam_score(text(9))[0] == 0.0               # 9/20 = 0.45 chính xác: chưa tính
    assert spam_score(text(8))[0] == pytest.approx(0.25)  # 8/20 = 0.40: tính


def test_verify_score_of_exactly_060_is_high():
    v = verify_score("vỡ đập chết người nghe nói")   # 0.15*2 + 0.30
    assert v["score"] == pytest.approx(0.60) and v["level"] == "HIGH"


def test_official_source_subtracts_exactly_035():
    v = verify_score("nghe nói chia sẻ gấp theo UBND")   # 0.30 + 0.35 - 0.35
    assert v["score"] == pytest.approx(0.30) and v["level"] == "LOW"


def test_source_without_other_signals_adds_no_signal_text():
    assert verify_score("theo thông báo của UBND")["signals"] == []
