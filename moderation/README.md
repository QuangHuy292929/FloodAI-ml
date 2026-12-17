# Kiểm duyệt nội dung hỗ trợ bằng AI (bản thử nghiệm)

> **Giới hạn quan trọng nhất:** không có phần nào ở đây *xác minh sự thật*. Phần "cần kiểm chứng" chỉ cho biết bài có dấu hiệu tin đồn hoặc có khớp dữ liệu mưa của hệ thống hay không, để người duyệt xem kỹ.

Gợi ý mức ưu tiên cho người kiểm duyệt khi duyệt bài cộng đồng. **Không tự duyệt hay tự xóa bài**; quyết định cuối cùng vẫn của người.

## Cách hoạt động

| Thành phần | Phương pháp | Dữ liệu |
|---|---|---|
| `toxic` (ngôn từ độc hại) | TF-IDF (từ 1-2 gram + ký tự 2-5 gram) + hồi quy logistic | ViCTSD (`tarudesu/ViCTSD`), nhãn Toxicity |
| `abusive` (xúc phạm/thù ghét) | như trên | ViHSD (`visolex/ViHSD`), nhãn label_id ≥ 1 |
| `spam` | **luật** (`spam_rules.py`): từ khóa quảng cáo, liên kết, số điện thoại *kèm* quảng cáo, ký tự lặp | không huấn luyện |

Đầu ra: `LIKELY_OK`, `REVIEW`, `REVIEW_HIGH`, kèm điểm và lý do. Dùng thư viện tiêu chuẩn (scikit-learn), không cần GPU, mô hình dưới vài MB.

## Kết quả đo

**Tập test chính thức của từng bộ dữ liệu** (đã bỏ bình luận trùng nguyên văn với tập train). Chi tiết trong `model/metrics.json`.

| Mô hình | n test | Tỉ lệ dương | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| toxic (ViCTSD) | 989 | 0,110 | 0,853 | 0,516 |
| abusive (ViHSD) | 5.857 | 0,179 | 0,918 | 0,757 |
| spam đánh giá sản phẩm (ViSpamReviews, **không dùng**) | 3.918 | 0,273 | 0,935 | 0,871 |

Mô hình `toxic` yếu: ở ngưỡng bắt 91% bài độc hại nó gắn cờ 47% số bài, nên chỉ dùng ở ngưỡng cao.

**Mô hình spam huấn luyện trên đánh giá sản phẩm bị loại** vì lệch miền: trên bài tin mưa lũ hợp lệ, điểm trung vị là 0,53, tức nó coi mọi bài không giống đánh giá sản phẩm là spam. Số liệu tốt trên tập test của chính nó (AUC 0,935) không có ý nghĩa với ứng dụng này.

**Kiểm tra trên bài tin mưa lũ** (`domain_samples.json`, `domain_holdout.json`). Do **tôi tự viết** nên **không phải benchmark**:

| Bộ mẫu | Bài hợp lệ bị gắn cờ | Spam bắt được | Xúc phạm bắt được |
|---|---:|---:|---:|
| Bộ 1 (ngưỡng và luật được chỉnh sau khi xem) | 1/24 | 11/12 | 10/10 |
| Bộ 2 (viết sau khi chốt ngưỡng, chạy một lần) | 0/19 | 5/8* | 8/8 |

\* Lần chạy đầu bộ 2 tính 5/8 nhưng một mẫu bắt do nhầm lý do (bộ xúc phạm chấm một chuỗi "aaaa bbbb" là 0,91). Theo cơ chế đúng, chỉ 4/8. Tôi sửa luật ký tự lặp sau đó, nên con số 5/8 hiện nay **không còn là phép đo sạch** với phần luật này. Ba spam vẫn bị bỏ sót là quảng cáo tuyển dụng/đầu tư viết khéo.

## Hạn chế (cần nói thẳng khi trình bày)

- Dữ liệu huấn luyện là bình luận tin tức và mạng xã hội, **không phải bài đăng của ứng dụng**. Chưa có tập bài thật được người kiểm duyệt gắn nhãn, nên chưa biết hiệu năng thật.
- Hai bộ mẫu miền mưa lũ nhỏ (43 bài) và tự viết. Ngưỡng mặc định (`moderate.py`) chọn thận trọng theo bộ này, chỉ là điểm xuất phát.
- Luật spam chỉ bắt được quảng cáo có từ khóa quen thuộc.
- **Chưa kiểm duyệt ảnh.** Chỉ xử lý văn bản.
- **Không xác minh được sự thật.** Bài viết lịch sự, trơn tru nhưng sai sự thật vẫn có thể ra `LIKELY_OK` và `LOW`.
- Điểm `toxic` và `abusive` có thể sai với tiếng lóng, viết không dấu, mỉa mai hoặc trích dẫn lời chửi.

## Cách cải thiện đúng hướng

Ghi lại quyết định của người kiểm duyệt (duyệt hoặc từ chối kèm lý do) làm nhãn thật, rồi huấn luyện lại trên bài của ứng dụng. Đây là cách duy nhất cho số đo có ý nghĩa.


## Kiểm thử

```powershell
cd "D:/Repo/flood ai/ml/moderation"; python -m pytest tests -q                       # 77 test
cd "D:/Repo/flood ai/backend"; dotnet test FloodAI.Tests                             # toàn bộ test .NET
```

- **Giá trị biên:** đúng tại, ngay dưới và ngay trên từng ngưỡng (30 mm/ngày, 10 mm/giờ, 5 mm, 0,5 mm, cửa sổ 24 giờ `[now-1h, now+24h)`, giới hạn 10.000 ký tự, điểm 0,35/0,60, 0,90/0,97 của mô hình,...), cộng dữ liệu rỗng, `null`, giá trị thiếu.
- **Ngẫu nhiên (hạt giống cố định, chạy lại được):** kiểm tra các tính chất phải luôn đúng: không bao giờ ném lỗi, điểm luôn nằm trong [0,1], `Fold` và `normalize` lũy đẳng, thêm mưa không làm một khẳng định "được hỗ trợ" mất hỗ trợ, bài chỉ nói về ngập không bao giờ bị coi là "không khớp", client AI không sập trước phản hồi JSON bất kỳ hay văn bản ngẫu nhiên (kể cả emoji ở vị trí cắt).
- **Kiểm thử đột biến:** cố ý sửa sai từng ngưỡng rồi xem test có thất bại không. .NET: 13/13 đột biến bị bắt. Python: lần đầu 19/25, 6 đột biến sống sót cho thấy 6 chỗ test còn hở; sau khi bổ sung test thì 25/25 bị bắt. Cần lưu ý: kết quả này chỉ có nghĩa khi bản gốc đạt toàn bộ test (có lần tôi viết test sai làm bản gốc thất bại, khi đó mọi đột biến đều "bị bắt" một cách vô nghĩa).
- **Các test này không chứng minh mô hình đúng:** chúng kiểm tra logic ngưỡng và độ bền, không đo độ chính xác của mô hình trên bài thật.

## Chạy

```powershell
cd "D:/Repo/flood ai/ml/moderation"
python train.py                       # tải lại dữ liệu vào data/ trước (xem phần nguồn), huấn luyện, ghi model/
python -m pytest tests -q
python -m uvicorn service:app --host 127.0.0.1 --port 8100
```

Nguồn dữ liệu (công khai trên Hugging Face, trích dẫn theo thẻ dữ liệu của từng bộ): `tarudesu/ViCTSD`, `visolex/ViHSD`, `visolex/ViSpamReviews`.


## "Cần kiểm chứng" (không phải kiểm tra sự thật)

Gồm hai nguồn gợi ý độc lập, gộp bằng `VerificationPolicy` (.NET).

**1. Dấu hiệu tin đồn từ văn phong** (`verify_rules.py` + mô hình văn phong tùy chọn)
- Luật: tin nhạy cảm (vỡ đập, có người chết,...) *một mình không bị gắn cờ*, vì tin thật cũng dùng các từ này. Điểm chỉ tăng mạnh khi kèm truyền miệng ("nghe nói"), kêu gọi chia sẻ dây chuyền, phóng đại, và giảm khi có dẫn nguồn ("theo UBND", "theo bản tin Đài KTTV").
- Mô hình văn phong `unreliable.joblib`: hồi quy logistic trên VLSP 2020 ReINTEL (`truongpdd/vslp_2020_ReIntel`, 4.590 bài). Trên tập valid của chính nó: ROC-AUC 0,924 (n=466 sau khi bỏ 44 bài trùng train). Chỉ nâng mức lên MEDIUM khi điểm ≥ 0,85 (độ chính xác trên valid 0,88, recall 0,34).

**Đo trên bài tin mưa lũ tự viết (không phải benchmark):**

| Bộ mẫu | Luật bắt tin đồn / gắn nhầm hợp lệ | AUC luật | AUC mô hình ReINTEL |
|---|---|---:|---:|
| Dễ (8 tin đồn, 16 hợp lệ; viết khi đã biết từ khóa của luật nên **gần như tuần hoàn**) | 8/8 / 0/16 | 1,00 | 0,74 |
| Khó (8 tin đồn dùng từ ngoài danh sách, 8 hợp lệ có "nghe nói", "chia sẻ"; chạy một lần) | **0/8** / 0/8 | 0,31 | 0,75 |

Kết luận thẳng: luật chỉ nhận ra tin đồn rập khuôn, **bỏ sót hoàn toàn** tin đồn viết khác. Mô hình ReINTEL tốt trên dữ liệu của chính nó nhưng sang miền mưa lũ chỉ còn AUC ~0,75. Cả hai yếu; chỉ nên dùng làm gợi ý.

**2. Đối chiếu khẳng định về mưa với dữ liệu thời tiết** (`ClaimDataCrossCheck.cs`, .NET)
- Nhận diện khẳng định bằng luật từ khóa: mưa to/lớn/như trút nước,... và ngập/nước dâng/lũ.
- So với dữ liệu hệ thống có: mưa cả ngày hôm nay, mưa 24 giờ tới, mưa lớn nhất một giờ, mưa hiện tại (Open-Meteo, mô hình theo ô lưới).
- `SUPPORTED_BY_DATA` (mưa hôm nay ≥ 30 mm hoặc một giờ ≥ 10 mm), `NOT_SUPPORTED_BY_DATA` (bài nói mưa lớn nhưng hôm nay < 5 mm, 24 giờ tới < 10 mm và hiện tại < 0,5 mm), còn lại `INCONCLUSIVE`. Các ngưỡng là kinh nghiệm, **chưa hiệu chỉnh**.
- Bài chỉ nói về ngập **không bao giờ** bị coi là "không khớp", vì lũ sông có thể do mưa thượng nguồn hoặc mưa những ngày trước.
- **Không có dữ liệu mưa của những ngày đã qua**, nên không đánh giá được bài nói về mưa hôm qua.
- `NOT_SUPPORTED` nâng mức cần kiểm chứng lên một bậc; kết quả luôn kèm bằng chứng số.
- Chưa thử với dữ liệu thời tiết thật qua endpoint (chỉ có test đơn vị với dữ liệu giả).

## Endpoint đã bổ sung

`GET /api/v1/admin/moderation/queue/assessed` trả thêm `dataCheck` và `verificationLevel` cho từng bài.

## Tích hợp backend .NET (không đổi cơ sở dữ liệu)

Bật bằng cấu hình `ContentModeration:BaseUrl` (ví dụ `http://127.0.0.1:8100/`). Để trống thì tắt tính năng.

- `GET /api/v1/admin/moderation/queue/assessed`: hàng chờ kiểm duyệt kèm gợi ý AI. `sort=risk` sắp lại **trong trang hiện tại** (không sắp toàn hàng chờ).
- `POST /api/v1/admin/moderation/assess`: chấm một đoạn văn bản bất kỳ. Trả 503 khi dịch vụ AI không sẵn sàng.

Nếu dịch vụ AI tắt hoặc lỗi, hàng chờ vẫn trả bình thường, `assessment` là `null` (đã có test).

**Chưa làm:** lưu điểm vào cơ sở dữ liệu, cập nhật OpenAPI. Giao diện Admin Web nằm ở FloodAIAdmin#1; endpoint backend nằm ở FloodAIBackend#22. Hai endpoint trên **chưa được thử từ đầu đến cuối với token Admin và cơ sở dữ liệu thật** trong phiên làm việc này; đã kiểm tra dịch vụ Python qua HTTP và client .NET bằng test đơn vị.
