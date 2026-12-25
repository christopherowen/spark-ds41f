"""Reproduce the synthetic screenshot benchmark against an existing local vLLM API."""
import argparse
import base64
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WARMUP = "Сколько строк данных в таблице? Ответь только числом."
PROMPT = ('Прочитай все шесть строк таблицы с картинки. Верни только шесть строк в исходном порядке, '
          'без заголовка, без нумерации и разметки. В каждой строке четыре поля через | в порядке слева направо: '
          'русское название|английское слово|сумма|код. Сохрани регистр, каждую цифру, точку, нули и латинские буквы кода. '
          'Если поле неразборчиво, поставь вместо него ?. Не угадывай.')
PROMPT_SHA256 = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()
BUDGETS = (1024, 2048, 4096)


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


def rescore(archive, truth, order):
    cases = {case["name"]: case for case in order}
    seen = set()
    totals = {}
    with archive.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            cap, name = record["cap"], record["name"]
            key = (cap, name)
            case = cases[name]
            if cap not in BUDGETS or key in seen:
                raise ValueError(f"unexpected or duplicate budget and case: {key}")
            if record["sha256"] != case["sha256"] or record["prompt_sha256"] != PROMPT_SHA256:
                raise ValueError(f"image or prompt hash differs: {key}")
            rows = parse_rows(record["raw_content"] or "")
            hit = matches(truth[case["case_index"]], rows)
            correct = sum(map(sum, hit))
            if (rows, hit, correct) != (record["rows"], record["matched"], record["correct"]):
                raise ValueError(f"archived score differs from rescored result: {key}")
            for kind in (case["kind"], "all"):
                total = totals.setdefault((cap, kind), {"correct": 0, "fields": 0, "images": 0})
                total["correct"] += correct
                total["fields"] += 24
                total["images"] += 1
            seen.add(key)
    if not totals or any(row["images"] != len(order) for (cap, kind), row in totals.items() if kind == "all"):
        raise ValueError("expected one complete set of fixtures per budget in the archive")
    for (cap, kind), total in sorted(totals.items()):
        print(json.dumps({"cap": cap, "kind": kind, **total}))


def check_budget(profile_path, budget):
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    for section in ("add_serve_options", "serve_options"):
        value = profile.get(section, {}).get("--hf-overrides")
        if value is not None:
            if json.loads(value).get("vision_max_n_token") == budget:
                return
            break
    raise ValueError(f"{profile_path} does not explicitly set a Vision budget of {budget}")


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


def score_case(case, budget, data, seconds, truth):
    choice = data["choices"][0]
    content = choice["message"]["content"]
    if content is not None and not isinstance(content, str):
        raise ValueError("expected a text completion")
    rows = parse_rows(content or "")
    hit = matches(truth[case["case_index"]], rows)
    return {
        **case, "cap": budget, "prompt_sha256": PROMPT_SHA256, "raw_content": content,
        "correct": sum(map(sum, hit)), "matched": hit, "rows": rows, "seconds": seconds,
        "prompt_tokens": data["usage"]["prompt_tokens"],
        "completion_tokens": data["usage"]["completion_tokens"],
        "finish": choice["finish_reason"],
    }


def write_record(stream, record):
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    stream.flush()


def run(args, truth, order):
    check_budget(args.profile, args.budget)
    if args.out.exists():
        raise FileExistsError(args.out)
    for case in order:
        content = (args.fixtures / (case["name"] + ".png")).read_bytes()
        if hashlib.sha256(content).hexdigest() != case["sha256"]:
            raise ValueError(f"fixture hash differs: {case['name']}")

    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    # Keep failed attempts and publish a complete output without replacing an existing file.
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=args.out.parent, prefix=args.out.name + ".partial.", delete=False
    ) as stream:
        partial = Path(stream.name)
        warmup = (args.fixtures / "12-1-4k.png").read_bytes()
        stage = "warmup"
        case = {"name": "12-1-4k"}
        try:
            request_case(client, args.base_url, args.model, warmup, WARMUP)
            time.sleep(5)
            stage = "scored"
            for case in order:
                image = (args.fixtures / (case["name"] + ".png")).read_bytes()
                data, seconds = request_case(client, args.base_url, args.model, image, PROMPT)
                write_record(stream, score_case(case, args.budget, data, seconds, truth))
        except (Exception, KeyboardInterrupt) as error:
            failure = {"type": type(error).__name__}
            if isinstance(error, urllib.error.HTTPError):
                failure["http_status"] = error.code
            write_record(stream, {**case, "cap": args.budget, "stage": stage, "error": failure})
            print(f"Partial run saved to {partial}", file=sys.stderr)
            raise
    os.link(partial, args.out)
    partial.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="vLLM base URL including /v1")
    parser.add_argument("--model", default="deepseek-v4.1-flash")
    parser.add_argument("--fixtures", type=Path, default=ROOT / "fixtures")
    parser.add_argument("--budget", type=int, choices=BUDGETS, help="Budget already set in the server profile")
    parser.add_argument("--profile", type=Path, help="Serving profile declaring the requested Vision budget")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rescore", type=Path, metavar="ARCHIVE", help="Rescore original answer text offline")
    args = parser.parse_args()
    truth = {r["index"]: r["rows"] for r in json.loads((ROOT / "truth.json").read_text(encoding="utf-8"))}
    order = json.loads((ROOT / "fixture-order.json").read_text(encoding="utf-8"))
    if len(order) != 192 or len({r["sha256"] for r in order}) != 192:
        raise ValueError("expected a manifest of 192 distinct fixtures")
    run_options = (args.budget, args.profile, args.out)
    if args.rescore is not None:
        if any(option is not None for option in run_options):
            parser.error("--rescore is used separately from --budget, --profile and --out")
        rescore(args.rescore, truth, order)
    else:
        if any(option is None for option in run_options):
            parser.error("--budget, --profile and --out are required for a serving run")
        run(args, truth, order)


if __name__ == "__main__":
    main()
