# FloodAI-ml

Mã Python hỗ trợ hệ thống FloodAI. Gồm hai phần độc lập, đều là **thử nghiệm** và có giới hạn nêu rõ bên dưới.

| Thư mục | Làm gì | Là học máy? |
|---|---|---|
| [`lisflood_glofas/`](lisflood_glofas/README.md) | Chạy mô hình thủy văn **LISFLOOD** (lõi của GloFAS) cục bộ với mưa dự báo từ Open-Meteo, phục vụ kết quả theo hình dạng Open-Meteo Flood API cho backend | **Không.** Mô hình vật lý, không huấn luyện từ dữ liệu |
| [`moderation/`](moderation/README.md) | Gợi ý mức ưu tiên cho người kiểm duyệt bài cộng đồng: ngôn từ xúc phạm/độc hại, spam, dấu hiệu tin đồn | Một phần: hai bộ phân loại TF-IDF + hồi quy logistic, phần còn lại là luật |
| [`docker/`](docker/Dockerfile.lisflood) | Image Docker cho LISFLOOD (PCRaster, GDAL, `lisflood-model`) | |

## Liên quan tới các repo khác

- Backend .NET: [FloodAIBackend#21](https://github.com/QuangHuy292929/FloodAIBackend/pull/21) (nguồn LISFLOOD) và [#22](https://github.com/QuangHuy292929/FloodAIBackend/pull/22) (gợi ý AI cho hàng chờ kiểm duyệt).
- Admin web: [FloodAIAdmin#1](https://github.com/lengoquocbo/FloodAIAdmin/pull/1).

## Chạy nhanh

```powershell
# Kiểm duyệt (cần tải dữ liệu công khai rồi huấn luyện)
cd moderation
pip install -r requirements.txt
python download_data.py
python train.py ; python train_unreliable.py
python -m pytest tests -q
python -m uvicorn service:app --host 127.0.0.1 --port 8100

# LISFLOOD (xem lisflood_glofas/README.md để chuẩn bị bản đồ tĩnh GloFAS, settings và Docker)
pip install -r lisflood_glofas/requirements.txt
python -m pytest lisflood_glofas/tests -q
```

Dữ liệu huấn luyện và mô hình đã huấn luyện **không nằm trong git**: dữ liệu là các bộ công khai của bên thứ ba (kiểm tra giấy phép từng bộ trước khi dùng ngoài mục đích học tập), mô hình tái tạo được bằng hai lệnh `train`. Bản đồ tĩnh và đầu ra của LISFLOOD cũng rất lớn nên bị bỏ qua (`.gitignore`).

## Giới hạn quan trọng

**LISFLOOD cục bộ**
- Chưa hiệu chỉnh và **chưa kiểm định với số đo thực**. Kết quả khác chuỗi GloFAS trên Open-Meteo (ví dụ cao khoảng 1,8 lần ở Củng Sơn trong một năm, cao hơn 2–5 lần ở Thành Mỹ khi lưu lượng thấp). Nguyên nhân chưa được xác định.
- Bản đồ tĩnh dành cho LISFLOOD 4.x nhưng image dùng `lisflood-model` 5.1.0; chưa kiểm tra sự khác biệt này ảnh hưởng thế nào.
- Đã tắt nhu cầu nước, tưới tiêu, hồ và hồ chứa (bộ GloFAS v4 không có hồ chứa nào trong lưu vực Vu Gia–Thu Bồn). Mới chạy Vu Gia–Thu Bồn và Sông Ba.
- Mưa lấy từ Open-Meteo; bản miễn phí có hạn mức gọi theo giờ nên các lần chạy dài (warmup) dễ chạm giới hạn.

**Kiểm duyệt**
- **Không xác minh sự thật.** "Cần kiểm chứng" chỉ nhận ra văn phong tin đồn rập khuôn và đối chiếu lượng mưa với dữ liệu hệ thống; luật bỏ sót hoàn toàn tin đồn viết khác (0/8 trên bộ mẫu khó).
- Huấn luyện trên bình luận tin tức/mạng xã hội, không phải bài của ứng dụng; chưa có nhãn thật từ người kiểm duyệt. Các bộ mẫu miền mưa lũ do chính tác giả viết, **không phải benchmark**.
- Chỉ xử lý văn bản, chưa xử lý ảnh.
