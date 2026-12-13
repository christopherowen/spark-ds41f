"""Carry the exact quantized MLA result to WO-A. Test both sides together."""
from pathlib import Path
import ast
import json
import statistics
import sys
import tempfile


def producer(s):
    """Reuse the pinned extend kernel's quantizer. Leave decode untouched."""
    head, tail = s.split("    def extend_body(", 1)
    tail = "    def extend_body(" + tail
    p = tail.index("    def decode_body(")
    part, rest = tail[:p], tail[p:]
    part = part.replace("        Output,\n    ):", "        Output,\n        SF,\n    ):")
    a = part.index("                                Output[row, hh,")
    b = part.index("            else:\n                for h, d in T.Parallel(block_H, D):", a)
    part = part[:a]+"""                                Output[row, hh, (r % blocks_per_head) * 32 + e] = (
                                    T.Cast(T.float8_e4m3fn, X[r, e] * inv[r])
                                )
                        for r in T.Parallel(h_chunk * blocks_per_head):
                            hidx = h0 + h_base + r // blocks_per_head
                            if hidx < heads:
                                SF[row, hidx, r % blocks_per_head] = T.Cast(
                                    T.uint8, T.reinterpret(scale[r], T.uint32) >> 23
                                )
""" + part[b:]
    part = part.replace("                        Output[row, h0 + h, d] = 0",
                        """                        Output[row, h0 + h, d] = 0
                for h, k in T.Parallel(block_H, blocks_per_head):
                    if h0 + h < heads:
                        SF[row, h0 + h, k] = 127""")
    # Change both extend signatures and pass the new scale buffer.
    for n in (16,12):
        indent = " "*n
        decl = indent+"Output: T.Tensor([rows, heads, D], dtype),"
        use = indent+"    Output,\n"+indent+")"
        assert decl in rest and use in rest
        rest = rest.replace(decl,decl.replace("dtype", "T.float8_e4m3fn")+"\n"+indent+
                            "SF: T.Tensor([rows, heads, D // 32], T.uint8),",1)
        rest = rest.replace(use, use.replace("Output,", "Output,\n"+indent+"    SF,"),1)
    return head+part+rest


def consumer(s):
    """Expand the activation panel to BF16 just before the unmodified MMA."""
    a = s.index("    def gemm_fp8w_bf16_cast(")
    b = s.index("    return gemm_fp8w_bf16_cast", a)
    body = s[a:b]
    body = body.replace("A: T.Tensor((M, groups * K), T.bfloat16),",
                        """A: T.Tensor((M, groups * K), T.float8_e4m3fn),
        AS: T.Tensor((M, groups * K // 32), T.uint8),""")
    body = body.replace("            W_shared = ", """            AQ = T.alloc_shared((block_M, block_K), T.float8_e4m3fn)
            AX = T.alloc_shared((block_M, block_K // 32), T.float32)
            W_shared = """)
    i = body.index("                _w8a16_step(")
    j = body.index("                if shards > 1:",i)
    body = body[:i]+"""                T.copy(A[by * block_M, g * K + ko * block_K], AQ)
                for r, c in T.Parallel(block_M, block_K // 32):
                    if by * block_M + r < M:
                        ee = T.Cast(T.uint32, AS[by * block_M + r, g * (K//32) + ko * (block_K//32) + c])
                        AX[r, c] = T.reinterpret(T.shift_left(ee, 23), T.float32)
                    else:
                        AX[r, c] = T.float32(0)
                for i, j in T.Parallel(block_M, block_K):
                    A_shared[i, j] = T.Cast(
                        T.bfloat16, T.Cast(T.float32, AQ[i,j]) * AX[i, j//32]
                    )
                _w8a16_weights(W, E, W_shared, S_shared, B_shared, n0, ko, block_N, block_K)
                T.gemm(A_shared, B_shared, C_local, transpose_B=True)
""" + body[j:]
    return s[:a]+body+s[b:]


def check():
    root = Path(__file__).resolve().parents[2] / "packages/spark_ds41/spark_ds41/tilelang"
    for fn,name in [(producer,"sparse_mla"),(consumer,"gemm")]:
        ast.parse(fn((root/(name+".py")).read_text()))
    print("Both specializations parsed.")

def run():
    from mla import case, ref, torch, variant
    from spark_ds41.tilelang import gemm
    torch.manual_seed(1017)
    with tempfile.TemporaryDirectory() as path:
        root = Path(path)
        # Apply the same 16-coordinate scale reuse to both sides.
        source = Path(ref.__file__).read_text()
        dense = variant(root,"baseline_v16", source)
        compact = variant(root,"compact_v16", producer(source))
        packed = variant(root,"compact_wo", consumer(Path(gemm.__file__).read_text()))
        def project(mod, width, height=96):
            return mod.fp8w_bf16_gemm_cast(1024,4096,2,block_M=height,block_N=width,
                                          block_K=64,shards=4,num_stages=2)
        wo = {"base":project(gemm,64), "compact":project(packed,64)}
        # Reuse each expanded input twice as much. Include a matching
        # BF16 control so any tile gain can be separated from compression.
        for key,mod in [("base128",gemm), ("compact128",packed)]:
            try:
                wo[key] = project(mod,128,64)
            except Exception as exc:
                print("compile-failed", key, type(exc).__name__, str(exc)[:780])
        print("compiled WO-A",list(wo))
        weights = (torch.randn((2048,4096),device="cuda")*16).to(torch.float8_e4m3fn)
        codes = torch.randint(113,119,(64,128),device="cuda",dtype=torch.uint8)
        for page in [128,256]:
            def attend(mod):
                return mod.sparse_mla_fwd_v41(16,128,512,page,"extend",
                                              swa_page_size=128,block_H=16,threads=128)
            attention = {"base":attend(dense), "compact":attend(compact)}
            print("compiled attention",page)
            for n,extent,partial,holes in (
                (513,4096,True,True),(2000,2048,True,False),
                (2560,32768,False,False),(16192,16384,False,False),
                (2000,131072,False,False),
            ):
                if page==256 and n>2560:
                    continue
                args = case(n,extent,page,partial,holes)
                x = torch.empty_like(args[0])
                q = torch.empty_like(x,dtype=torch.float8_e4m3fn)
                sf = torch.empty((n,16,16),device="cuda",dtype=torch.uint8)
                out = {k:(torch.empty((n,2048),device="cuda",dtype=q.dtype),
                          torch.empty((n,64),device="cuda",dtype=sf.dtype)) for k in wo}

                def launch(k, ev=None):
                    plain = k.startswith("base")
                    attention["base" if plain else "compact"](*args, *((x,) if plain else (q,sf)))
                    if ev is not None:
                        ev.record()
                    activation = (x.view(n,-1),) if plain else (q.view(n,-1),sf.view(n,-1))
                    wo[k](*activation,weights,codes,*out[k])

                def verify():
                    for offset in range(0,n,512):
                        s = slice(offset,offset+512)
                        scale = (sf[s].int()<<23).view(torch.float32)
                        re = (q[s].float().view(-1,16,16,32)*scale.unsqueeze(-1)).bfloat16()
                        assert torch.isfinite(x[s]).all().item()
                        assert torch.equal(x[s].view(torch.int16), re.view_as(x[s]).view(torch.int16)), (n,page,offset)
                    for tag in wo:
                        if tag=="base":
                            continue
                        for i,(base,test) in enumerate(zip(out["base"],out[tag])):
                            diff = int((base.view(torch.uint8)!=test.view(torch.uint8)).sum().item())
                            assert diff==0,(n,page,tag,i,diff)

                for k in wo:
                    launch(k)
                verify()
                graphs = {}
                if sys.argv[1:]==["graph"]:
                    for k in wo:
                        graphs[k] = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graphs[k]):
                            launch(k)
                    for k in graphs:
                        graphs[k].replay()
                    verify()
                events = []
                for i in range(10):
                    for k in list(wo)[::1 if i%2==0 else -1]:
                        a,b,c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
                        a.record()
                        if graphs:
                            graphs[k].replay()
                        else:
                            launch(k,b)
                        c.record()
                        events.append((k,a,b,c))
                torch.cuda.synchronize()
                verify()
                us = {k:[round(1000*a.elapsed_time(c),2) for tag,a,b,c in events if tag==k] for k in wo}
                if not graphs:
                    for k in wo:
                        us[k+"_mla"] = [round(1000*a.elapsed_time(b),2) for tag,a,b,c in events if tag==k]
                        us[k+"_wo"] = [round(1000*b.elapsed_time(c),2) for tag,a,b,c in events if tag==k]
                med = {k:round(statistics.median(v),2) for k,v in us.items()}
                print("record",json.dumps(dict(page=page,rows=n,extent=extent,graph=bool(graphs),
                        partial=partial,holes=holes,exact=True,us=us,med=med,
                        peak=torch.cuda.max_memory_allocated())))
                print("median",page,n,extent,med)
                del args,x,q,sf,out,graphs
    print("SUCCESS")


if __name__=="__main__":
    if sys.argv[1:]==["--check"]:
        check()
    else:
        run()
