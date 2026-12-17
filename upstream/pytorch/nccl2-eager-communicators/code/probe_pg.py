# Free GPU memory after init_process_group('nccl') and three new_group() calls, before and after a collective.
# Run with torch 2.13 and torch 2.16 on one GPU:  python probe_pg.py
import os, torch, torch.distributed as dist
def free(): f, t = torch.cuda.mem_get_info(); return round(f / 2 ** 30, 3)
torch.cuda.set_device(0); print('ctx', free(), flush=True)
dist.init_process_group('nccl', init_method='tcp://127.0.0.1:29533', world_size=1, rank=0); print('init_pg', free(), flush=True)
for i in range(3):
    g = dist.new_group([0], backend='nccl'); print('new_group', i, free(), flush=True)
x = torch.ones(1, device='cuda'); dist.all_reduce(x); print('allreduce world', free(), flush=True)
dist.all_reduce(x, group=g); print('allreduce grp', free(), flush=True)
print(torch.__version__, torch.cuda.nccl.version())
os._exit(0)
