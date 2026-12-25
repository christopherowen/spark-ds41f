"""Reproduce the synthetic screenshot benchmark against an existing local vLLM API."""
import argparse
import base64
import hashlib
import json
import re
import time
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WARMUP = "Сколько строк данных в таблице? Ответь только числом."
PROMPT = ('Прочитай все шесть строк таблицы с картинки. Верни только шесть строк в исходном порядке, '
          'без заголовка, без нумерации и разметки. В каждой строке четыре поля через | в порядке слева направо: '
          'русское название|английское слово|сумма|код. Сохрани регистр, каждую цифру, точку, нули и латинские буквы кода. '
          'Если поле неразборчиво, поставь вместо него ?. Не угадывай.')


def parse_rows(text):
    result = []
    for line in text.splitlines():
        line = line.strip().strip("|").strip()
        if not line or line.startswith("```") or "Название" in line or re.fullmatch(r"[-:| ]+", line):
            continue
        cells = [unicodedata.normalize("NFC", value.strip()) for value in line.split("|")]
        if len(cells) == 4:
            result.append(cells)
    return result


def matches(golden, actual):
    return [[value == actual[i][j] if i < len(actual) else False
             for j, value in enumerate(row)] for i, row in enumerate(golden)]


def request_case(client, base_url, model, image, prompt):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = base64.b64encode(image).decode("ascii")
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 640,
        "chat_template_kwargs": {"thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + payload}},
        ]}],
    }
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    start = time.monotonic()
    with client.open(req, timeout=300) as response:
        data = json.load(response)
    return data, time.monotonic()-start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="vLLM base URL including /v1")
    p.add_argument("--model", default="deepseek-v4.1-flash")
    p.add_argument("--fixtures", type=Path, default=ROOT/"fixtures")
    p.add_argument("--budget", type=int, choices=(1024,2048,4096), required=True, help="Budget already set in the server profile")
    p.add_argument("--out", type=Path, required=True)
    args=p.parse_args()
    client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    truth={r["index"]:r["rows"] for r in json.loads((ROOT/"truth.json").read_text())}
    order=json.loads((ROOT/"fixture-order.json").read_text())
    if len(order) != 192 or len({r["sha256"] for r in order}) != 192:
        raise ValueError("expected a manifest of 192 distinct fixtures")
    for case in order:
        content = (args.fixtures / (case["name"] + ".png")).read_bytes()
        if hashlib.sha256(content).hexdigest() != case["sha256"]:
            raise ValueError(f"fixture hash differs: {case['name']}")
    with args.out.open("x",encoding="utf-8") as stream:
        warmup = (args.fixtures / "12-1-4k.png").read_bytes()
        request_case(client, args.base_url, args.model, warmup, WARMUP)
        time.sleep(5)
        for case in order:
            image = (args.fixtures / (case["name"] + ".png")).read_bytes()
            data, seconds = request_case(client, args.base_url, args.model, image, PROMPT)
            choice = data["choices"][0]
            rows = parse_rows(choice["message"].get("content") or "")
            hit = matches(truth[case["case_index"]], rows)
            result = {
                **case, "cap": args.budget, "correct": sum(map(sum, hit)),
                "matched": hit, "rows": rows, "seconds": seconds,
                "prompt_tokens": data["usage"]["prompt_tokens"],
                "completion_tokens": data["usage"]["completion_tokens"],
                "finish": choice["finish_reason"],
            }
            stream.write(json.dumps(result,ensure_ascii=False)+"\n")
            stream.flush()


if __name__=="__main__":
    main()
