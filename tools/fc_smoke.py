"""CPU check that DORY_FROZEN_CACHE gives the same output (first and second forward)."""
import os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.modules["tokamax.experimental.torch_tpu.ops.gdn2"] = None
import torch
torch.set_num_threads(10)
sys.path.insert(0, "/workspace/code")
import dory2_torchtpu as dory2
m = dory2.load_dory2("/workspace/base", device="cpu", dtype=torch.bfloat16)
m.eval()
ids = torch.randint(0, 1000, (1, 64))
with torch.no_grad():
    dory2._FCACHE = None
    ref = m(ids, loops=2)
    dory2._FCACHE = {}
    a = m(ids, loops=2)
    n = len(dory2._FCACHE)
    b = m(ids, loops=2)
print("cached tensors", n, "max diff first", float((a - ref).abs().max()), "second", float((b - ref).abs().max()))
print("FC_SMOKE_OK" if n > 0 and torch.equal(a, ref) and torch.equal(b, ref) else "FC_SMOKE_FAIL")
