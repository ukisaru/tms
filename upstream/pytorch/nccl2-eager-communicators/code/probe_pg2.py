# Same measurement with one new_group(), for comparing environment variables and backends.
#   python probe_pg2.py x           as is
#   python probe_pg2.py h|f|hf      without HealthCheckHook (h) and/or the flight recorder (f)
#   BK=nccl-lazy python probe_pg2.py x   other backend name
import os, sys, torch, torch.distributed as dist, torch.distributed.distributed_c10d as C
def free(): f, t = torch.cuda.mem_get_info(); return round(f / 2 ** 30, 3)
m = sys.argv[1]
if 'h' in m: C.HealthCheckHook = type('H', (), {'attach': staticmethod(lambda pg: None)})
if 'f' in m: C._maybe_attach_flight_recorder = lambda *a, **k: None
torch.cuda.set_device(0); print(m, 'ctx', free(), flush=True)
BK = os.environ.get('BK', 'nccl')
dist.init_process_group(BK, init_method='tcp://127.0.0.1:2953%d' % len(m), world_size=1, rank=0); print('init_pg', free(), flush=True)
g = dist.new_group([0], backend=BK); print('new_group', free(), flush=True)
x = torch.ones(1, device='cuda'); dist.all_reduce(x, group=g); print('allreduce grp', free(), flush=True)
os._exit(0)
