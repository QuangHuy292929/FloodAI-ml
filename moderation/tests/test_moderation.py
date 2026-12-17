import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from spam_rules import spam_score  # noqa: E402


def test_phone_alone_is_not_spam():  # bài cứu hộ hợp lệ thường có số liên hệ
    assert spam_score("Cần thuyền cứu hộ ở thôn 3, gọi 0905 111 222 hoặc 114.")[0] < 0.5


def test_ad_with_phone_and_link_is_spam():
    score, signals = spam_score("Vay tiền nhanh lãi suất thấp, zalo 0905 123 456, www.vay88.com")
    assert score >= 0.8 and signals


def test_gibberish_repetition_is_flagged():
    assert spam_score("aaaaaaaaa bbbbbbbbb ccccccccc dddddddd eeeeeeeee fffffff")[0] >= 0.5


@pytest.fixture(scope="module")
def client():
    if not (Path(__file__).resolve().parents[1] / "model" / "abusive.joblib").exists():
        pytest.skip("Chưa huấn luyện mô hình (chạy train.py)")
    from service import app
    return TestClient(app)


def test_empty_text_is_likely_ok(client):
    r = client.post("/moderate", json={"text": "   "}).json()
    assert r["suggestion"] == "LIKELY_OK" and r["reasons"] == []


def test_flood_report_is_not_flagged_and_abuse_is(client):
    ok = client.post("/moderate", json={"text": "Nước sông Thu Bồn đang lên nhanh, bà con nên chuẩn bị di dời đồ đạc."}).json()
    bad = client.post("/moderate", json={"text": "Mày là thằng ngu, đồ óc chó, cút đi"}).json()
    assert ok["suggestion"] == "LIKELY_OK"
    assert bad["suggestion"] in ("REVIEW", "REVIEW_HIGH") and bad["scores"]["abusive"] > ok["scores"]["abusive"]
    assert set(ok["scores"]) == {"toxic", "abusive", "spam"} and ok["model_version"]


def test_response_shape_and_length_limit(client):
    assert client.post("/moderate", json={"text": "x" * 10001}).status_code == 422


from verify_rules import verify_score  # noqa: E402


def test_chain_message_with_sensitive_claim_is_high():
    v = verify_score("SHARE GẤP!!! Nghe nói đập thủy điện vừa vỡ, chia sẻ để mọi người biết")
    assert v["level"] == "HIGH" and v["signals"]


def test_sensitive_claim_alone_is_not_flagged_because_real_reports_use_these_words():
    assert verify_score("Hôm qua có 2 người chết vì sạt lở ở Nam Trà My, đang tìm kiếm.")["level"] == "LOW"


def test_official_source_lowers_the_score():
    chain = verify_score("Nghe nói hồ xả lũ, chia sẻ để mọi người biết")["score"]
    sourced = verify_score("Nghe nói hồ xả lũ, chia sẻ để mọi người biết. Theo thông báo của UBND tỉnh đã xác nhận")["score"]
    assert sourced < chain


def test_rules_miss_rumors_written_without_known_phrases():
    # Giới hạn đã biết: luật chỉ bắt văn phong tin đồn rập khuôn.
    assert verify_score("Mới nhận được tin từ người quen bên trên, sáng mai đê sẽ bị phá, thu dọn đi")["level"] == "LOW"


def test_service_returns_verification(client):
    r = client.post("/moderate", json={"text": "Share gấp! Nghe nói vỡ đập rồi, chia sẻ để mọi người biết"}).json()
    assert r["verification"]["level"] in ("MEDIUM", "HIGH") and "signals" in r["verification"]
