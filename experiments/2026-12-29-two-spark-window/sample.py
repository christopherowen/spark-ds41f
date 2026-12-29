"""usage: sample.py OUT   Until stopped: time, bytes read from the drive and MemAvailable (KiB) every 20 ms,
and every 5 s a line with the GPU's temperature and clock."""
import subprocess, sys, threading, time

out = open(sys.argv[1], "w", buffering=1 << 16)


def gpu():
    while True:
        text = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip().replace(",", "")
        out.write(f"gpu {time.time():.2f} {text}\n")
        out.flush()
        time.sleep(5)


threading.Thread(target=gpu, daemon=True).start()
while True:
    read = next(int(l.split()[5]) * 512 for l in open("/proc/diskstats") if l.split()[2] == "nvme0n1")
    free = next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
    out.write(f"{time.time():.3f} {read} {free}\n")
    time.sleep(0.02)
