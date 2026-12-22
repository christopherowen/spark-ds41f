"""Emit a deterministic synthetic request or its expected file. No network access."""

import argparse
import json
import random
import sys

HEADER = '''"""Parcel tariffs for the fictional Northwind regional network."""

from dataclasses import dataclass

HANDLING_FEE_CENTS = 175


@dataclass(frozen=True)
class Rate:
    base_cents: int
    per_kg_cents: int
    limit_kg: int
    transit_days: int


RATES = {
'''
END = '''}


def quote(lane: str, weight_g: int) -> tuple[int, int]:
    """Return price in cents and expected transit days for a parcel."""
    if weight_g <= 0:
        raise ValueError("weight must be positive")
    rate = RATES[lane]
    if weight_g > 1000 * rate.limit_kg:
        raise ValueError("parcel exceeds this lane's limit")
    kg = (weight_g + 999) // 1000
    cost = HANDLING_FEE_CENTS + rate.base_cents + kg * rate.per_kg_cents
    return cost, rate.transit_days


def cheapest(lanes: list[str], grams: int, deadline_days: int) -> str:
    eligible = [lane for lane in lanes
                if RATES[lane].transit_days <= deadline_days
                and grams <= RATES[lane].limit_kg * 1000]
    if not eligible:
        raise LookupError("no matching lane")
    return min(eligible, key=lambda name: (quote(name, grams), name))
'''


def fixture(n):
    r = random.Random(364820)
    codes = ["".join(r.sample("ABCDEFGHJKLMNPQRSTUVWXYZ", 3)) for _ in range(28)]
    lanes = sorted(r.sample([(a, b) for a in codes for b in codes if a != b], n))
    assert len(set(lanes)) == n
    rows = [
        f'    "{a}-{b}": Rate({r.randrange(321, 3000)}, {r.randrange(21, 500)}, {r.randrange(8, 81)}, {r.randrange(1, 13)}),\n'
        for a, b in lanes
    ]
    return HEADER + "".join(rows) + END


def build(case, model):
    source = fixture(65 if case == "short" else 217)
    payload = {"model": model, "max_tokens": 12288, "stream": True}
    path = "samples/parcel_rates/fiction/tariffs.py" if case == "path" else "tariffs.py"
    edit = "Edit tariffs.py. Change the line HANDLING_FEE_CENTS = 175 to HANDLING_FEE_CENTS = 225. Leave every other byte unchanged, including whitespace, comments and the trailing newline. Do not abbreviate or omit any code."
    expected = source.replace("HANDLING_FEE_CENTS = 175", "HANDLING_FEE_CENTS = 225")
    if case == "middle":
        edit = 'Edit tariffs.py. Replace the rate entry "NWX-PAY": Rate(1905, 333, 29, 9), with "NWX-PAY": Rate(1906, 333, 29, 9), Keep the original indentation. Change only this one price. Leave every other byte unchanged, including whitespace, comments and the trailing newline. Do not abbreviate or omit any code.'
        expected = source.replace("Rate(1905, 333, 29, 9)", "Rate(1906, 333, 29, 9)")
    if case in ("cycle", "single"):
        params = {
            "model": model,
            "temperature": 0,
            "chat_template_kwargs": {"thinking": False},
        }
        if case == "cycle":
            block = "".join(source[len(HEADER) :].splitlines(keepends=True)[:51])
            prompt = (
                "Do a lossless text duplication test. Return the following two identical groups of data three times in a row (six groups in total), concatenated verbatim with no separator. Preserve indentation and the final newline. No markdown, no count labels and no explanation. The data starts after <data> and ends before </data>.\n<data>\n"
                + block * 2
                + "</data>"
            )
            params.update(max_tokens=7600)
        else:
            prompt = "Repeat the token ping."
            params.update(max_tokens=900, allowed_token_ids=[58093])
        params["messages"] = [{"role": "user", "content": prompt}]
        return params, None
    if case == "plain":
        task = " Return only the complete updated file, without any Markdown fences or explanation."
    else:
        task = ' Return the entire updated file using exactly one write_file tool call, with path "tariffs.py" and content containing the complete updated Python source. No other response.'
        payload["tool_choice"] = {"type": "auto"}
        payload["tools"] = [
            {
                "name": "write_file",
                "description": "Submit complete file contents for review. Supply path first and content second.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                    "additionalProperties": False,
                },
            }
        ]
    text = edit + task + "\n\nCurrent file tariffs.py:\n<file>\n" + source + "</file>\n"
    payload["messages"] = [
        {"role": "user", "content": text.replace("tariffs.py", path)}
    ]
    return payload, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case", choices=("short", "long", "path", "plain", "middle", "cycle", "single")
    )
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument(
        "--expected",
        action="store_true",
        help="print the complete reference Python file",
    )
    args = parser.parse_args()
    payload, expected = build(args.case, args.model)
    if args.expected:
        if expected is None:
            parser.error("repetition controls have no expected file")
        sys.stdout.buffer.write(expected.encode("utf-8"))
    else:
        print(json.dumps(payload))


if __name__ == "__main__":
    main()
