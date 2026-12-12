import os, sys
os.environ["SPARK_NANWATCH_CHECK_TOPK"] = "1"
sys.path.insert(0, "/tmp/hook")
import torch
import spark_nanwatch as nw
i64 = dict(dtype=torch.int64)
nw.STATE["t"] = {
    "step": torch.tensor(7, **i64), "nt": torch.tensor(30, **i64),
    "kar": torch.arange(nw.CACHE_ROWS, **i64),
    "kfirst": torch.zeros(nw.KSLOTS, **i64), "krow": torch.zeros(nw.KSLOTS, **i64),
    "kval": torch.zeros((nw.KSLOTS, 4), **i64), "kcount": torch.zeros(nw.KSLOTS, **i64),
    "krows": torch.zeros(nw.KSLOTS, **i64), "kchecks": torch.zeros(nw.KSLOTS, **i64),
}
ref = torch.randint(0, 1 << 20, (32, 512), dtype=torch.int32)
got = ref.clone()
ks = nw.kslot(20, "gather")
nw._check_topk(ks, got, ref, 32)            # identical: nothing recorded
assert nw.STATE["t"]["kfirst"][ks] == 0 and nw.STATE["t"]["kchecks"][ks] == 1
got[31, 5] = -1                              # padding row (31 >= nt 30): ignored
nw._check_topk(ks, got, ref, 32)
assert nw.STATE["t"]["kfirst"][ks] == 0
got[17, 100:103] = 99                        # live row 17, three entries differ
got[22, 0] = 5
nw._check_topk(ks, got, ref, 32)
t = nw.STATE["t"]
print("first", int(t["kfirst"][ks]), "row", int(t["krow"][ks]), "val", t["kval"][ks].tolist(),
      "ref", int(ref[17, 100]), "count", int(t["kcount"][ks]), "rows", int(t["krows"][ks]),
      "checks", int(t["kchecks"][ks]), "slot", nw.kslot_name(ks))
t["step"].fill_(9)
nw._check_topk(ks, got, ref, 32)             # second mismatch keeps the first record
print("after", int(t["kfirst"][ks]), int(t["krow"][ks]), int(t["kcount"][ks]), int(t["krows"][ks]))
