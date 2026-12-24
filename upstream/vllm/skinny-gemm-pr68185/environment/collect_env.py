"""Print the software and GPU settings of this machine (written to environment/<gpu>.txt)."""
import platform
import sys
import subprocess

import torch
import triton


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return repr(e)


p = torch.cuda.get_device_properties(0)
print("gpu:", torch.cuda.get_device_name(0))
print("compute_capability:", "%d.%d" % torch.cuda.get_device_capability(0))
print("sms:", p.multi_processor_count)
print("l2_cache_mb:", round(getattr(p, "L2_cache_size", 0) / 2**20, 1))
print("memory_gib:", round(p.total_memory / 2**30, 1))
print("driver:", sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader"))
print("power_limit_w:", sh("nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits"))
print("sm_clock_max_mhz:", sh("nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits"))
print("python:", platform.python_version())
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("cublas:", sh(sys.executable + " -m pip list 2>/dev/null | grep -i -E 'nvidia-cublas'"))
print("triton:", triton.__version__)
print("os:", platform.platform())
