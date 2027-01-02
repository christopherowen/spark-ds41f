"""Rows and loops through a runaway_guard.py. No GPU, no server.

    pip install tokenizers==0.23.3
    python check_rows.py <runaway_guard.py> <tokenizer.json>

The row shapes are those of guard_offline.py in issue 1525.
"""
import importlib.util
import sys
from types import SimpleNamespace

from tokenizers import Tokenizer

spec = importlib.util.spec_from_file_location("runaway_guard", sys.argv[1])
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)
tok = Tokenizer.from_file(sys.argv[2])
ROWS = {
    "SQL seed rows": lambda i: f"INSERT INTO settings (user_id, theme, language, notify, active) VALUES ({i}, 'light', 'cs', true, true);",
    "JSON fixtures": lambda i: f'  {{"id": {i}, "type": "sensor", "enabled": true, "unit": "celsius", "interval": 60, "tags": []}},',
    "HTML table rows": lambda i: f'<tr class="row"><td class="id">{i}</td><td class="status">open</td><td class="action"><a href="/items/{i}">Edit</a></td></tr>',
    "Python tests": lambda i: f"def test_case_{i}(client):\n    response = client.get('/items/{i}')\n    assert response.status_code == 200\n",
    "CSV, varied values": lambda i: f"{i},{i * 7919 % 997},{i * 104729 % 9973},{'abcdefgh'[i % 8]}{i * 31 % 101}",
}
LINE = "INSERT INTO settings (user_id, theme) VALUES (1, 'light');\n"
FILE = "\n".join(map(ROWS["Python tests"], range(300))) + "\n"


def run(name, text):
    ids = tok.encode(text, add_special_tokens=False).ids
    guard = g.RunawayGuard()
    request = SimpleNamespace(output_token_ids=[g.DEEPSEEK_V41_DSML_ATOM_TOKEN_ID], prompt_token_ids=None)
    guard.observe_output_tokens("r", request.output_token_ids[:], request=request)
    for at in range(0, len(ids), 7):
        request.output_token_ids.extend(ids[at : at + 7])
        reason = guard.observe_output_tokens("r", ids[at : at + 7], request=request)
        if reason:
            print(f"{name:34} {len(ids):7} tokens -> stopped at {min(at + 7, len(ids))} ({reason})")
            return
    print(f"{name:34} {len(ids):7} tokens -> finishes")


for count in (150, 2000):
    for name, row in ROWS.items():
        run(f"{name}, {count} rows", "\n".join(map(row, range(1, count + 1))))
run("one file written twice", FILE * 2)
run("loop: one line", LINE * 3000)
run("loop: a file of about 8,000 tokens", FILE * 6)
run("loop: one line with a counter", "".join(f"INSERT INTO t (id, v) VALUES ({i}, 'x');\n" for i in range(3000)))
