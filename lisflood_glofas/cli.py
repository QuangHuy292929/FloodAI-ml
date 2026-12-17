from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timezone

import httpx

from .config import load_config
from .runner import RunError, forecast, warmup


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="lisflood_glofas")
    p.add_argument("--config", required=True)
    sub = p.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("warmup", help="Chạy nguội để tạo trạng thái ban đầu")
    w.add_argument("--start", required=True, type=date.fromisoformat)
    w.add_argument("--catchment")
    r = sub.add_parser("run", help="Bắt kịp trạng thái và chạy dự báo 8 ngày")
    r.add_argument("--catchment")
    s = sub.add_parser("serve", help="Phục vụ kết quả theo hình dạng Open-Meteo Flood API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8090)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.cmd == "serve":
        import uvicorn
        from .service import create_app
        uvicorn.run(create_app(cfg), host=args.host, port=args.port)
        return 0
    selected = [c for c in cfg.catchments if args.catchment in (None, c.name)]
    if not selected:
        print("Không có lưu vực phù hợp.", file=sys.stderr)
        return 2
    today = datetime.now(timezone.utc).date()
    failed = False
    with httpx.Client() as client:
        for c in selected:
            try:
                if args.cmd == "warmup":
                    warmup(cfg, c, client, args.start, today)
                else:
                    forecast(cfg, c, client, today)
                print(f"{c.name}: OK")
            except RunError as error:
                failed = True
                print(f"{c.name}: {error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
