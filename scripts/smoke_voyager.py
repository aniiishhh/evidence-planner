"""Small real requests; print only credential-free diagnostics."""

import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from evidence_planner.provider import Voyager


def check(kind):
    api = Voyager(timeout=60)
    try:
        if kind == "embedding":
            vectors, r = api.embed(
                [
                    "A hierarchical browser agent plans subtasks.",
                    "A reactive agent chooses individual actions.",
                ]
            )
            detail = {"shape": list(vectors.shape)}
        elif kind == "vision":
            img = Image.new("RGB", (400, 160), "white")
            ImageDraw.Draw(img).text((30, 45), "Metric: SUCCESS   Value: 42", fill="black", font_size=26)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            r = api.chat(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Read the metric and value in this image. Respond briefly.",
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/png;base64,"
                                    + base64.b64encode(buf.getvalue()).decode()
                                },
                            },
                        ],
                    }
                ],
                model="qwen3-vl-32b",
                max_tokens=120,
            )
            detail = {"content": r["response"]["choices"][0]["message"].get("content")}
        else:
            schema = {
                "type": "object",
                "properties": {"metric": {"type": "string"}, "k": {"type": "integer"}},
                "required": ["metric", "k"],
                "additionalProperties": False,
            }
            r = api.chat(
                [{"role": "user", "content": "Extract metric=success and k=3 into the schema."}],
                schema=schema,
                max_tokens=200,
            )
            choice = r["response"]["choices"][0]
            content = choice["message"]["content"]
            if not content or choice.get("finish_reason") == "length":
                raise ValueError("Schema response is empty or truncated")
            parsed = json.loads(content)
            assert parsed == {"metric": "success", "k": 3}, parsed
            detail = {"content": parsed}
        return {
            "kind": kind,
            "status": "pass",
            "model": r["request"]["model"],
            "elapsed_ms": r["elapsed_ms"],
            "replayed": r["replayed"],
            **detail,
        }
    except Exception as e:
        return {
            "kind": kind,
            "status": "failed",
            "error_type": type(e).__name__,
            "error": str(e)
            if isinstance(e, (RuntimeError, ValueError))
            else "Request or adapter failed; inspect locally",
        }
    finally:
        api.close()


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        checks = list(pool.map(check, ("schema", "embedding", "vision")))
    out = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "qualification": "Connectivity/format tests on simple inputs, not extraction accuracy.",
    }
    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/voyager-smoke.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
