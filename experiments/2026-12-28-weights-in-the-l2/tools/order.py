"""usage: order.py DIR   (runs/first of 2026-12-28-mma-throughput)

Dense decode projections in the order in which that experiment timed them, with their warm and cold times in us."""
import glob, gzip, json, sys

for path in sorted(glob.glob(f"{sys.argv[1]}/eager*.json.gz")):
    data = json.load(gzip.open(path))
    for place, case in enumerate(data["cases"]):
        name, config, shapes = case["json_key"]
        if name == "gemm_mxfp8_kernel" and case.get("time"):
            made, time = data["configs"][config]["call"], case["time"]
            print(path.split("/")[-1].split("--")[0], place, made.split(", block_M")[0] + ")", "rows", shapes[4][0], "warm", time["warm"]["without_us"], "cold", time["cold"]["without_us"], sep="\t")
