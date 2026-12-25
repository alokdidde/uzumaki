"""Serve Jag (https://huggingface.co/xyzzzh/Jag, Apache 2.0) over HTTP for ``JagGrounder``.

Jag needs its own Python environment (torch 2.10, transformers 5.9, Pillow; see Jag's
``requirements-inference.txt``) and a checkout of its code (https://github.com/xyzzzh/Jag):

    python -m uzumaki.perception.jag_server --jag-code ~/Jag --checkpoint ~/jag-model

POST /ground with JSON ``{"image": <base64 PNG>, "expression": "the orange"}`` answers
``{"box": [x0, y0, x1, y1], "seconds": s}`` in image pixels. CPU by default.
"""

from __future__ import annotations

import argparse
import base64
import importlib
import io
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m uzumaki.perception.jag_server")
    parser.add_argument("--jag-code", required=True, help="checkout of github.com/xyzzzh/Jag")
    parser.add_argument("--checkpoint", default="xyzzzh/Jag")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--port", type=int, default=8090)
    options = parser.parse_args(argv)
    sys.path.insert(0, options.jag_code)
    torch: Any = importlib.import_module("torch")
    jag: Any = importlib.import_module("jag.predict")
    image_module: Any = importlib.import_module("PIL.Image")

    torch.set_num_threads(options.threads)
    predictor: Any = jag.GroundingPredictor.from_checkpoint(
        options.checkpoint, device=options.device, weight_dtype="fp32"
    )

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - http.server's name
            length = int(self.headers.get("Content-Length", 0))
            request = json.loads(self.rfile.read(length))
            image = image_module.open(io.BytesIO(base64.b64decode(request["image"]))).convert("RGB")
            started = time.perf_counter()
            inputs = jag.inference_inputs(
                predictor.processor,
                image,
                request["expression"],
                predictor.max_pixels,
                predictor.max_length,
            )
            with torch.inference_mode():
                outputs = predictor.model(**inputs)
            result = jag.prediction_to_result(outputs.logits[0], image.size)
            body = json.dumps(
                {"box": result["bbox_xyxy"], "seconds": round(time.perf_counter() - started, 3)}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            return

    HTTPServer(("127.0.0.1", options.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
