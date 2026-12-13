"""On TP4 compare fresh, shared and different-prefix completions against a fixed control."""
from pathlib import Path
import json
import secrets
import subprocess
import sys
import hashlib

root = Path.cwd()
pin = json.loads((root / "config/sonar.json").read_text())["revision"]
client = root / ".work/sonar" / pin
if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=client, text=True).strip() != pin or subprocess.check_output(["git", "status", "--porcelain"], cwd=client):
    raise ValueError("need a clean pinned Sonar client")
sys.path.insert(0, str(client))
from sonar import behaviour

if not Path(behaviour.__file__).resolve().is_relative_to(client.resolve()):
    raise ValueError("unexpected client location")
out = Path(sys.argv[1])
ref = Path(sys.argv[2]) if len(sys.argv) > 2 else None
out.mkdir(mode=0o700, exist_ok=False)
model = "deepseek-v4.1-flash"
def call(label, tokens, salt, n, alias):
    response = behaviour._post("http://127.0.0.1:8000/v1/completions", dict(
        prompt=tokens, add_special_tokens=False, cache_salt=salt, max_tokens=n,
        seed=0, temperature=0, return_token_ids=True, return_tokens_as_token_ids=True,
        logprobs=5, model=alias, ignore_eos=True), 300)
    name = label+".json"
    (out / name).write_text(json.dumps(response))
    choice, = response["choices"]
    if choice["prompt_token_ids"] != tokens or len(choice["token_ids"]) != n or response["model"] != alias:
        raise ValueError(f"{label} changed input or incomplete response")
    def score(c):
        return c["token_ids"], c["logprobs"]["top_logprobs"], c["logprobs"]["token_logprobs"]
    scores = score(choice)
    matched = ref is None or scores == score(json.loads((ref / name).read_text())["choices"][0])
    count = response["usage"]["prompt_tokens_details"]["cached_tokens"]
    return scores, count, matched

def run():
    errors = 0
    hits = 0
    # Deliberately ordinary vocabulary ids. Each series has independent content and salt.
    for j,length in enumerate([128,129,255,256,257,384,513,2049,2559,2560,2561,4097,4341,8196,31798,32769,65541]):
        salt = secrets.token_hex(16)
        tokens = [100 + int.from_bytes(hashlib.sha256(f"{j}/{i}".encode()).digest()[:2],"big") % 16000 for i in range(length)]
        prefix = str(length)
        cold, c, base_ok = call(prefix+"-cold",tokens,salt,8,model)
        warm, w, repeat_ok = call(prefix+"-warm",tokens,salt,8,model)
        new = [*tokens[:-1], tokens[-1]+1]
        branch, b, branch_ok = call(prefix+"-branch",new,salt,4,model)
        other, z, fresh_ok = call(prefix+"-new",new,secrets.token_hex(16),4,model)
        ok = cold==warm and branch==other and base_ok and repeat_ok and branch_ok and fresh_ok and c==z==0
        hits += int(w>max(0,length-2560)) + int(b>max(0,length-2560))
        errors += int(not ok)
        print(prefix,"cached",w,b,"repeat",cold==warm,"branch",branch==other,"control",base_ok,repeat_ok,branch_ok,fresh_ok,flush=True)
    print("advanced hits",hits,"errors",errors,flush=True)
    return int(errors>0 or (ref is not None and not hits))
raise SystemExit(run())
