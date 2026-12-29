"""beside.py TIMES load|quiet TEST...: the tests again and again, each turn in a new process, beside a GPU load."""
import re, subprocess, sys, time

LOAD = """
import torch
a = torch.randn(6144, 6144, device="cuda"); b = torch.zeros(1 << 28, dtype=torch.uint8, device="cuda")
while True:
    for _ in range(20): a @ a; b.clone()
    torch.cuda.synchronize()
"""
times, load = int(sys.argv[1]), []
if sys.argv[2] == "load":
    load = [subprocess.Popen([sys.executable, "-c", LOAD]) for _ in range(2)]
    time.sleep(8)
bad = 0
try:
    for turn in range(times):
        run = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rf", "--tb=short", "-o", "faulthandler_timeout=60", *sys.argv[3:]],
                             capture_output=True, text=True, cwd="/opt/spark-ds41f/candidate/spark_ds41")
        print(f"turn {turn} {time.strftime('%T', time.gmtime())}: {(run.stdout.strip().splitlines() or [run.stderr[-300:]])[-1]}", flush=True)
        if "Timeout (" in run.stderr:
            print("\n".join(l[:200] for l in run.stderr.splitlines() if "Timeout (" in l or "File " in l)[:6000], flush=True)
        if run.returncode:
            bad += 1
            print("\n".join(l[:900] for l in run.stdout.splitlines() if re.match(r"WRONG|   |E  |FAILED|tests/.*Error|spark_ds41/.*Error", l)), flush=True)
finally:
    for p in load:
        p.kill()
print(f"{bad} of {times} turns failed")
