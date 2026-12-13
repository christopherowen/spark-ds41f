"""Isolated TP4 attention work. Each arm uses the original grouping and FP32 fold."""
from pathlib import Path
import importlib.util
import json
import statistics
import sys
import tempfile
import time

import torch
import vllm.tilelang_utils as tl
tl._ensure_tilelang_imported()
from spark_ds41.tilelang import sparse_mla as ref


def variant(folder, name, source):
    def edit(a, b):
        nonlocal source
        assert a in source, a
        source = source.replace(a, b, 1)

    if "slots" in name:
        edit("""                        if chunk < chunks:
                            T.ptx_wait_group(0)""", """                        if chunk < chunks:
                            if chunk + 1 < active_end:
                                load_copy_slots(chunk+1, slots, (chunk+1)*BI, copy_slot)
                            T.ptx_wait_group(0)""")
        edit("""                                stage_chunk(
                                    SwaRecords,
                                    IdxRecords,
                                    chunk + 1,
                                    slots,
                                    (chunk + 1) * BI,""", """                                issue_stage_chunk(
                                    SwaRecords,
                                    IdxRecords,
                                    chunk + 1,""")
    if "v8" in name or "v16" in name or "v4" in name:
        v = 16 if "v16" in name else 8 if "v8" in name else 4
        edit("""        for i, d in T.Parallel(BI, D):
            scale = T.cast(staged_idx_fp8[i, D // 2 + d // IDX_GROUP], dtype)
            KV_shared[i, d] = T.cast(staged_idx_fp4[i, d], dtype) * scale""",
             f"""        for tx in T.thread_binding(threads, thread="threadIdx.x"):
            for k in T.unroll(BI * D // (threads * {v})):
                pos = (k * threads + tx) * {v}
                i = pos // D
                d = pos % D
                scale = T.cast(staged_idx_fp8[i, D // 2 + d // IDX_GROUP], dtype)
                for j in T.vectorized({v}):
                    KV_shared[i, d+j] = T.cast(staged_idx_fp4[i, d+j], dtype) * scale""")
    if "skip" in name:
        edit("                    active_end = T.min(active_segs * G, chunks)",
             """                    active_end = T.min(swa_blocks + tilelang.cdiv(
                        T.max(IdxLengths[row], 0), BI), chunks)""")
        edit("                        if chunk < chunks:", "                        if chunk < active_end:")
    if "unroll" in name:
        edit("                    for c in T.serial(G):", "                    for c in T.unroll(G):")
    # Keep TileLang's source inspection and hashing intact for every module.
    path = folder / (name + ".py")
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(ref.__package__ + ".trial_" + name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def case(n, extent, page, partial, holes):
    device = "cuda"
    q = torch.randn((n, 16, 512), device=device, dtype=torch.bfloat16)
    row = torch.arange(n, device=device)
    pos = row + 127
    cos_sin = torch.randn((n+128, 64), device=device)
    sinks = torch.randn(16, device=device)
    slots = (row[:, None]+torch.arange(128, device=device)).int()
    live = torch.full((n,), 128, device=device, dtype=torch.int32)
    count = (n+255)//128*128
    swa = torch.randint(0,127,(count,528),device=device,dtype=torch.uint8)
    swa[:,512:] = 120
    swa = swa.view(-1, 128*528)
    idx = torch.randint(0,256,(extent,288),device=device,dtype=torch.uint8)
    idx[:,256:] = torch.randint(40,58,(extent,32),device=device,dtype=torch.uint8)
    idx = idx.view(-1, page*288)
    # A true permutation of each power-of-two extent, visiting disjoint slots.
    col = torch.arange(512, device=device)
    ids = ((row[:,None]*233 + col*701 + 31) % extent).int()
    lengths = torch.full((n,), 512, device=device, dtype=torch.int32)
    if partial:
        lengths = (row % 513).int()
        live = (row % 129).int()
        slots.masked_fill_(torch.arange(128, device=device)>=live[:,None],-1)
        ids.masked_fill_(col>=lengths[:,None],-1)
    if holes:
        ids[:,5::17] = -1
    pages = torch.randperm(extent//page, device=device, dtype=torch.int32)
    table = pages[None].expand(n,-1).contiguous()
    return (q,swa,slots,live,idx,ids,lengths,table,sinks,pos,cos_sin)


def run():
    t0 = time.monotonic()
    torch.manual_seed(1017)
    src = Path(ref.__file__).read_text()
    with tempfile.TemporaryDirectory() as path:
        plans = {"base":ref}
        for name in ("slots", "v4", "v8","v16","skip","slots_v8","slots_v8_skip","unroll"):
            plans[name] = variant(Path(path),name,src)
        for page in [128,256]:
            kernels = {}
            for name,mod in plans.items():
                try:
                    kernels[name] = mod.sparse_mla_fwd_v41(16,128,512,page,"extend",
                        swa_page_size=128,block_H=16,threads=128)
                except Exception as exc:
                    print("compile-failed",page,name,type(exc).__name__,str(exc)[:780])
                    if name == "base":
                        raise
            for n,extent,partial,holes in (
                (1024,4096,True,True), (2000,2048,True,False),
                (2560,32768,False,False), (16192,16384,False,False),
                (2000,131072,False,False),
            ):
                if page == 256 and n > 2560:
                    continue
                args = case(n,extent,page,partial,holes)
                out = {k:torch.empty_like(args[0]) for k in kernels}
                for k,fn in kernels.items():
                    fn(*args,out[k])
                torch.cuda.synchronize()
                assert torch.isfinite(out["base"]).all().item()
                def compare():
                    return {k:int((v.view(torch.int16)!=out["base"].view(torch.int16)).sum())
                            for k,v in out.items()}
                first = compare()
                events = []
                for i in range(10):
                    for k in list(kernels)[::1 if i%2==0 else -1]:
                        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        a.record()
                        kernels[k](*args,out[k])
                        b.record()
                        events.append((k,a,b))
                torch.cuda.synchronize()
                times = {k:[round(1000*a.elapsed_time(b),2) for tag,a,b in events if tag==k]
                         for k in kernels}
                med={k:round(statistics.median(v),1) for k,v in times.items()}
                last = compare()
                print("record",json.dumps(dict(page=page,rows=n,extent=extent,
                      partial=partial,holes=holes,first=first,last=last,us=times,med=med,
                      peak=torch.cuda.max_memory_allocated())))
                print("median",page,n,extent,med, "mismatches", sum(first.values())+sum(last.values()))
                del args,out
    print("SUCCESS",time.monotonic()-t0)


if __name__=="__main__":
    run()
