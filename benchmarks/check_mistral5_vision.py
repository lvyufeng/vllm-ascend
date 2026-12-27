# SPDX-License-Identifier: Apache-2.0
"""Check a fresh, isolated Nano --vision replica using only synthetic, inline images."""

import argparse
import base64
import io
import json
import secrets
import time
from pathlib import Path

import requests
from check_mistral5_api import MODEL, MODELS, Probe, metric, read_key
from PIL import Image


def square(size: int, color: str) -> str:
    # Vary one background pixel so a new invocation cannot hit a previous run.
    image = Image.new("RGB", (size, size), "white")
    image.paste(color, (size // 4, size // 4, 3 * size // 4, 3 * size // 4))
    image.putpixel((0, 0), tuple(secrets.token_bytes(3)))
    png = io.BytesIO()
    image.save(png, format="PNG")
    return "data:image/png;base64," + base64.b64encode(png.getvalue()).decode("ascii")


def counters(probe: Probe) -> tuple[float, float]:
    with probe.request("/metrics") as response:
        lines = response.text.splitlines()
    label = f'model_name="{MODEL}"'
    return metric(lines, "mm_cache_queries_total", label), metric(lines, "mm_cache_hits_total", label)


def check_image(probe: Probe, uri: str, color: str, size: int, repeat: bool) -> dict:
    content = [
        {"type": "image_url", "image_url": {"url": uri}},
        {"type": "text", "text": "What color is the square? Reply with one word."},
    ]
    queries, hits = counters(probe)
    start = time.monotonic()
    message, usage = probe.chat([{"role": "user", "content": content}], max_tokens=256)
    seconds = time.monotonic() - start
    new_queries, new_hits = counters(probe)
    grid = size // 28
    return dict(
        size=size,
        repeat=repeat,
        seconds=round(seconds, 3),
        prompt_tokens=usage["prompt_tokens"],
        correct=(message["content"] or "").strip().lower().rstrip(".") == color,
        enough_tokens=usage["prompt_tokens"] >= grid * (grid + 1),
        queries=new_queries - queries,
        hits=new_hits - hits,
    )


def validated(item: dict) -> bool:
    return item["correct"] and item["enough_tokens"] and item["queries"] == 1 and item["hits"] == int(item["repeat"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-key-file", type=Path, required=True)
    args = parser.parse_args()
    with requests.Session() as session:
        session.trust_env = False
        probe = Probe(session, 8000)
        probe.status(MODELS, 401)
        session.headers["Authorization"] = "Bearer " + read_key(args.api_key_file)
        probe.model()
        probe.idle()
        small = square(224, "red")
        checks = [
            check_image(probe, small, "red", 224, False),
            check_image(probe, small, "red", 224, True),
            check_image(probe, square(224, "blue"), "blue", 224, False),
            check_image(probe, square(1540, "red"), "red", 1540, False),
        ]
        probe.idle()
    ok = all(map(validated, checks))
    print(json.dumps(dict(ok=ok, images=checks), allow_nan=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
