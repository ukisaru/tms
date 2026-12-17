# Free GPU memory at each step of vLLM's distributed initialization (vLLM 0.35, one GPU).
#   MODEL=/path/to/Llama-3.1-8B-Instruct U=0.9 python probe_vllm_init.py
import os, sys, torch
os.environ.setdefault('VLLM_ENABLE_V1_MULTIPROCESSING', '0')
from vllm.distributed import parallel_state as PS
from vllm.v1.worker import gpu_worker as GW
def free(): f, t = torch.cuda.mem_get_info(); return round(f / 2 ** 30, 3)
def wrap(mod, name):
    o = getattr(mod, name, None)
    if o is None: return
    def w(*a, **k):
        b = free(); r = o(*a, **k); print('PROBE %-45s free %.3f -> %.3f' % (mod.__name__.split('.')[-1] + '.' + name, b, free()), flush=True); return r
    setattr(mod, name, w)
for n in ('init_distributed_environment', 'ensure_model_parallel_initialized', 'ensure_ec_transfer_initialized', 'init_batch_invariance', 'set_custom_all_reduce', 'override_envs_for_eplb'):
    wrap(GW, n)
for n in ('init_model_parallel_group', 'init_world_group', 'initialize_model_parallel'):
    wrap(PS, n)
_gc = PS.GroupCoordinator.__init__
def gc(self, *a, **k):
    b = free(); r = _gc(self, *a, **k)
    print('PROBE GroupCoordinator(%s) free %.3f -> %.3f  dev_comm=%s' % (getattr(self, 'unique_name', '?'), b, free(), type(getattr(self, 'device_communicator', None)).__name__), flush=True); return r
PS.GroupCoordinator.__init__ = gc
from vllm import LLM
try:
    LLM(model=os.environ['MODEL'], dtype='bfloat16', max_model_len=2176, gpu_memory_utilization=float(os.environ.get('U', '0.9')),
        enable_prefix_caching=False, enable_extensible_kv_cache=False, enforce_eager=True)
    print('INIT_OK')
except Exception as e:
    print('ERR', str(e)[:200])
os._exit(0)
