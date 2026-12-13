"""Exact CED lengths and output fingerprints on the experimental TP4 group."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

URL = "http://127.0.0.1:8000"
MODEL = "deepseek-v4.1-flash"
MAX = 1 << 20
SIZES = (1, 2, 4, 8, 16, 32, 64, 127, 128, 129, 218, 219, 256, 512, 513,
         1024, 2048, 2559, 2560, 2561, 4096, 8192, 16192, 16193, 16384,
         32768, 65536, 131072, 262144, 524288, MAX - 1)
FIELDS = ("time_to_first_token_seconds", "request_prefill_time_seconds")


def digest(obj):
    s = json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(s.encode()).hexdigest()


def clients():
    root = Path.cwd()
    pin = json.loads((root / "config/sonar.json").read_text())["revision"]
    client = root / ".work/sonar" / pin
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=client,text=True).strip()==pin
    assert not subprocess.check_output(["git","status","--porcelain"],cwd=client)
    sys.path[:0] = [str(client), str(root)]
    from sonar import behaviour, matrix
    for mod in (behaviour,matrix):
        assert Path(mod.__file__).resolve().is_relative_to(client.resolve())
    matrix.METRICS = tuple(dict.fromkeys([*matrix.METRICS,
                            *(f"vllm:{n}_{end}" for n in FIELDS for end in ("sum","count"))]))
    return behaviour, matrix


# Nominal Sonar 2K usually enters the 2,000-row direct WO path. At
# exactly 2,048 rows several layers use the split exchange instead.
SCREEN_ROWS = 2000


def check_screen(label, seed_digest, score):
    runs = json.loads(Path(__file__).with_name("delay_runs.json").read_text())
    refs = []
    for run in runs:
        header, *probes = run["boundary"]
        expected = [p for p in probes if p["kind"] == "range" and p["prompt"] == SCREEN_ROWS]
        if len(expected) != 3:
            raise ValueError(f"{label}: missing {SCREEN_ROWS}-row controls in {header['boot']}")
        refs.extend((header["seed_digest"], p["score"]) for p in expected)
    if len(runs) != 2 or len(set(refs)) != 1:
        raise ValueError(f"{label}: inconsistent 2K controls across {len(runs)} boots")
    if (seed_digest, score) != refs[0]:
        raise RuntimeError(f"{label}: cold {SCREEN_ROWS}-row mismatch, expected seed and "
                           f"token/score hashes {refs[0]}, observed {(seed_digest, score)}")


def run(label, window, *, screen_2k=False, holder="spark-lab: c82-span"):
    behaviour, matrix = clients()
    from spark_ds41f import lab

    def lease():
        h = lab.read_hold()
        if (not h or h.get("holder") != holder or h.get("window") != window
                or h.get("production_config") != "config/cluster.json"):
            raise RuntimeError(f"Exact probe requires {holder} in {window} restoring config/cluster.json")
        lab.beat(f"Exact CED lengths {label}",expected_window=window)
        stop = lab.window_should_close(h)
        if stop is not None:
            raise RuntimeError(f"Exact probe stopped for {window}: {stop}")

    lease()
    tokenized = behaviour._post(URL+"/tokenize",dict(model=MODEL,
                          prompt=matrix.filler(4096,1017),add_special_tokens=False),30)
    tokens = tokenized["tokens"]
    assert tokens and all(isinstance(t,int) for t in tokens)
    sizes = (SCREEN_ROWS,) if screen_2k else SIZES
    limit = SCREEN_ROWS if screen_2k else MAX
    full = (tokens*((limit+len(tokens)-1)//len(tokens)))[:limit]
    print(json.dumps(dict(boot=label,commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),seed_digest=digest(tokens),
        seed_length=len(tokens),sizes=sizes)),flush=True)

    def stats():
        metrics = matrix.scrape_metrics(URL)
        return {k.removeprefix("vllm:"):v for k,v in metrics.items()}

    def call(prompt):
        v = behaviour._post(URL+"/v1/completions",
            dict(model=MODEL,prompt=prompt,add_special_tokens=False,temperature=0,seed=0,
                 ignore_eos=True,cache_salt=uuid.uuid4().hex,max_tokens=1,return_token_ids=True,
                 return_tokens_as_token_ids=True,logprobs=5),480)
        ch, = v["choices"]
        u = v["usage"]
        assert v["model"]==MODEL and ch["prompt_token_ids"]==prompt
        assert u["prompt_tokens"]==len(prompt) and u["completion_tokens"]==len(ch["token_ids"])==1
        assert u["prompt_tokens_details"]["cached_tokens"]==0
        scores = ch["logprobs"]
        assert len(scores["top_logprobs"])==len(scores["token_logprobs"])==1
        return digest([ch["token_ids"],scores["token_logprobs"],scores["top_logprobs"]])

    def sample(kind,n,count):
        lease()
        print(f"begin {kind} {n} repeats={count}",file=sys.stderr,flush=True)
        prompt = full[:n]
        before = stats()
        assert before["num_requests_running"]==before["num_requests_waiting"]==0
        time.sleep(0.25)
        start = time.monotonic()
        scores = [call(prompt) for _ in range(count)]
        elapsed = time.monotonic()-start
        for _ in range(12):
            after = stats()
            if after["request_success_total"]-before["request_success_total"]>=count:
                break
            time.sleep(0.1)
        delta = {k:after[k]-v for k,v in before.items()}
        assert delta["request_success_total"]==count, (kind,n,delta["request_success_total"])
        assert all(delta[name+"_count"]==count for name in FIELDS)
        ms = {name:round(1000*delta[name+"_sum"]/count,5) for name in FIELDS}
        print(json.dumps(dict(kind=kind,prompt=n,count=count,elapsed=round(elapsed,6),
                 mean_ms=ms,score=scores[0],variants=len(set(scores)),sequence=digest(scores))),flush=True)
        return scores[0]

    if screen_2k:
        check_screen(label, digest(tokens), sample("range", SCREEN_ROWS, 1))
        print(f"{label}: {SCREEN_ROWS}-row token and scores matched both controls",
              file=sys.stderr, flush=True)
        return
    sample("warmup",2560,1)
    sample("warmup",2048,1)
    for n in sizes:
        sample("range",n,1)


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        api, matrix = clients()
        assert SIZES==tuple(sorted(set(SIZES))) and (SIZES[0],SIZES[-1]+1)==(1,MAX)
        assert all(f"vllm:{n}_sum" in matrix.METRICS for n in FIELDS)
        assert "vllm:request_success_total" in matrix.METRICS
        print("Client and length checks passed",len(SIZES))
    elif sys.argv[1:2] == ["--columns-2k"]:
        run(*sys.argv[2:], screen_2k=True, holder="spark-lab: c82-columns")
    elif sys.argv[1:2] == ["--screen-2k"]:
        run(*sys.argv[2:], screen_2k=True)
    else:
        run(*sys.argv[1:])
