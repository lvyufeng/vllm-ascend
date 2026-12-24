# SPDX-License-Identifier: Apache-2.0
"""Route torch.accelerator memory queries to torch.npu on torch 2.12.

torch 2.12's ``torch.accelerator.memory_*`` helpers only understand PyTorch's
built-in device allocators.  The torch_npu 2.12 wheel used with CANN 9.1 does
not register one, so these helpers fail with an internal device_allocator
assertion even though ``torch.npu.memory_*`` works.  vLLM main calls the
generic helpers while initializing a worker (MemorySnapshot, PeakTracker,
...) and in its memory profiler.

The wrappers only replace queries for NPU devices; every other device keeps
the original torch implementation.
"""

import torch


def _is_npu_device(device) -> bool:
    if device is None:
        return True
    if isinstance(device, torch.device):
        return device.type == "npu"
    if isinstance(device, int):
        return True
    if isinstance(device, str):
        return device == "npu" or device.startswith("npu:")
    return False


def _install_wrapper(accelerator_name: str, npu_name: str | None = None) -> None:
    original = getattr(torch.accelerator, accelerator_name, None)
    npu_fn = getattr(torch.npu, npu_name or accelerator_name, None)
    if original is None or npu_fn is None:
        return

    def wrapper(device=None, *args, **kwargs):
        if _is_npu_device(device):
            if device is None:
                return npu_fn(*args, **kwargs)
            return npu_fn(device, *args, **kwargs)
        return original(device, *args, **kwargs)

    setattr(torch.accelerator, accelerator_name, wrapper)


def _patch_accelerator_memory() -> None:
    _install_wrapper("memory_stats")
    _install_wrapper("memory_reserved")
    _install_wrapper("memory_allocated")
    _install_wrapper("max_memory_allocated")
    _install_wrapper("reset_peak_memory_stats")
    _install_wrapper("empty_cache")
    _install_wrapper("get_memory_info", "mem_get_info")


_patch_accelerator_memory()
