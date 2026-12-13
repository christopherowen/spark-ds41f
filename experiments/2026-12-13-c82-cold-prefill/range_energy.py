"""Exact lengths and summed NVML counter deltas on the experimental TP4 group."""
import ctypes as c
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
NODES = ("dgx1", "dgx2", "dgx3", "dgx4")
FIELDS = ("time_to_first_token_seconds", "request_prefill_time_seconds")
GROUP = 48


def digest(obj):
    s = json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(s.encode()).hexdigest()


def meter():
    # Keep one NVML handle per rank open between readings.
    lib = c.CDLL("libnvidia-ml.so.1")
    h = c.c_void_p()
    assert lib.nvmlInit_v2() == 0
    assert lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(h)) == 0
    try:
        for _ in sys.stdin:
            e, temp = c.c_ulonglong(), c.c_uint()
            assert lib.nvmlDeviceGetTotalEnergyConsumption(h, c.byref(e)) == 0
            assert lib.nvmlDeviceGetTemperature(h,0,c.byref(temp)) == 0
            mem = {l.split(":")[0]:int(l.split()[1]) for l in
                   Path("/proc/meminfo").read_text().splitlines() if l.startswith(("MemAvailable:", "SwapFree:"))}
            print(json.dumps([e.value, temp.value, mem["MemAvailable"], mem["SwapFree"]]),flush=True)
    finally:
        lib.nvmlShutdown()


class Meters:
    def __init__(self):
        relative = Path(__file__).resolve().relative_to(Path.cwd().resolve())
        commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        self.ps = []
        cmd = ('cd "$HOME/projects/spark-ds41f" && test "$(git rev-parse HEAD)" = '
               + commit + ' && exec python3 -I -B -u ' + str(relative) + ' --meter')
        for node in NODES:
            self.ps.append(subprocess.Popen(["ssh","-o","BatchMode=yes","-o","ConnectTimeout=6",node,cmd],
                                             stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True))

    def snap(self):
        for p in self.ps:
            p.stdin.write("read\n")
            p.stdin.flush()
        values = [json.loads(p.stdout.readline()) for p in self.ps]
        assert min(t[2] for t in values) > 4 * (1<<20), values
        return values

    def close(self):
        for p in self.ps:
            p.stdin.close()
        for p in self.ps:
            p.wait(timeout=10)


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


def run(label,window):
    behaviour, matrix = clients()
    from spark_ds41f import lab

    def lease():
        h = lab.read_hold()
        assert h and h.get("holder")=="spark-lab: c82-span" and h.get("window")==window
        assert h.get("production_config")=="config/cluster.json"
        lab.beat(f"Exact CED lengths {label}",expected_window=window)
        assert lab.window_should_close(h) is None

    lease()
    tokenized = behaviour._post(URL+"/tokenize",dict(model=MODEL,
                          prompt=matrix.filler(4096,1017),add_special_tokens=False),30)
    tokens = tokenized["tokens"]
    assert tokens and all(isinstance(t,int) for t in tokens)
    full = (tokens*((MAX+len(tokens)-1)//len(tokens)))[:MAX]
    print(json.dumps(dict(boot=label,commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],text=True).strip(),seed_digest=digest(tokens),
        seed_length=len(tokens),sizes=SIZES)),flush=True)
    meters = Meters()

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
        a = meters.snap()
        start = time.monotonic()
        scores = [call(prompt) for _ in range(count)]
        elapsed = time.monotonic()-start
        # The device energy reading changes about every tenth of a second.
        time.sleep(0.25)
        b = meters.snap()
        period = time.monotonic()-start
        for _ in range(12):
            after = stats()
            if after["request_success_total"]-before["request_success_total"]>=count:
                break
            time.sleep(0.1)
        delta = {k:after[k]-v for k,v in before.items()}
        assert delta["request_success_total"]==count, (kind,n,delta["request_success_total"])
        assert all(delta[name+"_count"]==count for name in FIELDS)
        ms = {name:round(1000*delta[name+"_sum"]/count,5) for name in FIELDS}
        energy = [end[0]-init[0] for init,end in zip(a,b)]
        assert min(energy)>0
        print(json.dumps(dict(kind=kind,prompt=n,count=count,elapsed=round(elapsed,6),
                 period=round(period,6),mean_ms=ms,start=a,end=b,rank_mj=energy,
                 j_per_request=round(sum(energy)/1000/count,5),score=scores[0],variants=len(set(scores)),
                 sequence=digest(scores))),flush=True)

    try:
        meters.snap()
        sample("warmup",2560,1)
        sample("warmup",2048,1)
        # Repeated cold requests amortize the meter update interval.
        for n in (2048,2560):
            sample("series",n,GROUP)
        for n in SIZES:
            sample("range",n,1)
    finally:
        meters.close()


if __name__=="__main__":
    if sys.argv[1:]==["--meter"]:
        meter()
    elif sys.argv[1:]==["--check"]:
        api, matrix = clients()
        assert SIZES==tuple(sorted(set(SIZES))) and (SIZES[0],SIZES[-1]+1)==(1,MAX)
        assert all(f"vllm:{n}_sum" in matrix.METRICS for n in FIELDS)
        assert "vllm:request_success_total" in matrix.METRICS
        print("Client and length checks passed",len(SIZES))
    else:
        run(*sys.argv[1:])
