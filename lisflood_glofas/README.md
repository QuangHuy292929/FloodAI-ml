# LISFLOOD (lõi GloFAS) + dự báo mưa

Thay nguồn lưu lượng Open-Meteo Flood API bằng LISFLOOD chạy cục bộ. Hợp đồng `GET /api/v1/flow-forecasts/{code}` **không đổi**.

```
Open-Meteo (mưa, T, ET0) ─► forcing NetCDF ─► lisflood ─► dis.nc ─► results/<trạm>.json
                                                                      │
backend .NET ◄── GET /v1/flood, /data/.../meta.json (service.py, cùng hình dạng Open-Meteo) ◄┘
```

.NET vẫn xác thực lưới/đơn vị/ngày, lưu snapshot, cache, so revision, tính tín hiệu P90/P95/P99. Khi bật LISFLOOD, `source` = `LISFLOOD_LOCAL`, `sourceProduct` = `lisflood_forecast`, `limitations` có thêm `LISFLOOD_LOCAL_RUN`, `RAINFALL_FORCING_OPEN_METEO_FORECAST`, `LISFLOOD_NOT_LOCALLY_CALIBRATED`. Snapshot hai engine không bị trộn khi tính revision. Không có cột ensemble (LISFLOOD chạy đơn định) nên `dataQuality` ghi `ENSEMBLE_INCOMPLETE`.

## Quy trình đã chạy thực tế (Vu Gia–Thu Bồn, LISFLOOD 5.1.0 trong Docker)

1. **Bản đồ tĩnh**: `remote_fetch` (Colab) đọc theo vùng bản đồ GloFAS v4.x của JRC, vì server JRC chậm từ Việt Nam. Giải nén vào `datasets/lisflood_data/static/`.
2. **Settings mẫu**: `settings_lat_lon-Run.xml` của repo `lisflood-usecases` đặt ở `datasets/lisflood_data/settings_templates/`.
3. **Lắp mô hình** (chạy trên máy chủ, cắt về đúng lưới forcing và tạo mặt nạ lưu vực từ `ldd`):

```python
from lisflood_glofas.assemble import assemble
assemble(static_dir, model_dir, [(15.725, 108.025), (15.725, 107.775)], bbox=(14.8, 15.9, 107.5, 108.6))
```

   Diện tích mặt nạ phải bằng tổng diện tích góp nước đã đăng ký của các trạm (đã kiểm: 5.256,7 km²). `mask.check_grid` so diện tích từng ô trạm với registry.
4. **`config.json`** (xem phần cấu hình dưới): đường dẫn trong container (`/data/...`), `textvar_overrides` trỏ tham số hiệu chỉnh tới bản đồ GloFAS, `textvar_add` bổ sung biến mới của LISFLOOD 5.1 mà mẫu cũ thiếu, `setoptions` tắt `wateruse`, `inflow`, hồ, hồ chứa, tưới lúa (chưa có dữ liệu) và bật `repEndMaps`.
5. **Warmup** rồi **run** trong container:

```powershell
docker run --rm -v "D:/Repo/flood ai/datasets/lisflood_data:/data" floodai-lisflood python -m lisflood_glofas --config /data/config.json warmup --start 2026-11-17
docker run --rm -v "D:/Repo/flood ai/datasets/lisflood_data:/data" floodai-lisflood python -m lisflood_glofas --config /data/config.json run
```

Kết quả đã quan sát: warmup 30 ngày chạy nguội (`InitLisflood=1`), lưu lưu lượng so Open-Meteo GloFAS cùng kỳ: tỉ số trung bình 0,93 (Nông Sơn) và 1,05 (Thành Mỹ), tương quan ~0,86; dự báo 8 ngày khởi động ấm tạo `results/*.json`; backend .NET với `Engine=LISFLOOD` trả HTTP 200.

Chưa làm: lưu vực khác (Sông Ba, Sông Hồng…), hồ/hồ chứa, nhu cầu nước, warmup dài (nên ≥ 6–12 tháng), kiểm định với số đo thực, và `docker compose` đầy đủ (image cần dựng lại để chứa mã mới).

## Vận hành

```powershell
python -m lisflood_glofas --config lisflood_glofas\config.json run     # lên lịch mỗi 3–6 giờ (Task Scheduler/cron)
python -m lisflood_glofas --config lisflood_glofas\config.json serve   # 127.0.0.1:8090
```

`run` bắt kịp trạng thái đến hôm qua (mưa ERA5/phân tích), rồi chạy 8 ngày D0–D7 từ hôm nay (UTC). Service trả 503 nếu kết quả không phải ngày UTC hiện tại, khi đó backend dùng snapshot cũ có nhãn STALE như trước.

Backend (`appsettings` hoặc biến môi trường):

```json
"FlowForecast": { "Engine": "LISFLOOD", "LisfloodBaseUrl": "http://127.0.0.1:8090/" }
```

Đặt `Engine` về `OPEN_METEO` (mặc định) để quay lại nguồn cũ.

## Giới hạn cần biết

- Chưa hiệu chỉnh/kiểm định với quan trắc Nông Sơn, Thành Mỹ; **không** coi là cảnh báo chính thức. Ngưỡng P90/P95/P99 vẫn lấy từ consolidated_v4 của ô GloFAS, nên chuỗi LISFLOOD cục bộ có thể lệch phân phối so với ngưỡng. Nên so với chuỗi Open-Meteo GloFAS và số đo thực trước khi dùng.
- Mưa chỉ từ Open-Meteo (mô hình toàn cầu, độ phân giải thô) và nội suy tuyến tính từ lưới thưa (`sample_step_deg`). `e0`, `es0` xấp xỉ từ ET0 qua hệ số trong config.
- Open-Meteo miễn phí giới hạn số lời gọi theo điểm: lưu vực nhỏ như Vu Gia–Thu Bồn (~vài chục điểm thưa) ổn; lưu vực lớn như sông Hồng cần nguồn mưa dạng lưới (ECMWF/GFS open data) thay `forcing.fetch_daily`.
- Không điền số liệu thiếu: forcing thiếu ô nào là chạy thất bại.

## Kiểm thử

```powershell
cd "D:\Repo\flood ai\ml"; python -m pytest lisflood_glofas\tests -q
```

Test dùng Open-Meteo giả và LISFLOOD giả (`tests/fake_lisflood.py`) để kiểm tra điều phối, định dạng NetCDF/JSON và service, không kiểm tra độ đúng thủy văn.
