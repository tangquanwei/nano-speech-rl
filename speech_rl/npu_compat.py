"""设备兼容层：统一 Ascend NPU / CUDA / CPU 的接口。

使用方式：

    from speech_rl import npu_compat as device_utils

    device = device_utils.get_device()          # torch.device("npu:0") / ("cuda:0") / ("cpu")
    with device_utils.autocast():               # 自动选择 npu/cuda autocast，CPU 下为 no-op
        ...

优先级：NPU > CUDA > CPU。torch_npu 未安装时不报错，自动回退。
"""

from __future__ import annotations

import os
import random
from contextlib import contextmanager, nullcontext
from typing import Optional

import numpy as np
import torch

# ---------------------------------------------------------------------------
# NPU 探测：torch_npu 导入即完成 Ascend 后端注册
# ---------------------------------------------------------------------------
try:
    import torch_npu  # noqa: F401

    _HAS_TORCH_NPU = True
except ImportError:
    _HAS_TORCH_NPU = False


def is_npu_available() -> bool:
    """NPU 是否可用（torch_npu 已安装且存在设备）。"""
    return _HAS_TORCH_NPU and torch.npu.is_available()


def is_cuda_available() -> bool:
    return torch.cuda.is_available()


def get_device_type() -> str:
    """返回 "npu" / "cuda" / "cpu"。"""
    if is_npu_available():
        return "npu"
    if is_cuda_available():
        return "cuda"
    return "cpu"


# ---------------------------------------------------------------------------
# 设备
# ---------------------------------------------------------------------------

def get_device(index: Optional[int] = None) -> torch.device:
    """返回当前训练应使用的设备。

    index 为 None 时使用 LOCAL_RANK 环境变量（分布式），否则为 0。
    """
    device_type = get_device_type()
    if device_type == "cpu":
        return torch.device("cpu")
    if index is None:
        index = int(os.environ.get("LOCAL_RANK", 0))
    return torch.device(f"{device_type}:{index}")


def set_device(index: int) -> None:
    """设置当前进程的默认设备（分布式每个进程绑一张卡）。"""
    device_type = get_device_type()
    if device_type == "npu":
        torch.npu.set_device(index)
    elif device_type == "cuda":
        torch.cuda.set_device(index)


def current_device() -> int:
    device_type = get_device_type()
    if device_type == "npu":
        return torch.npu.current_device()
    if device_type == "cuda":
        return torch.cuda.current_device()
    return -1


def device_count() -> int:
    device_type = get_device_type()
    if device_type == "npu":
        return torch.npu.device_count()
    if device_type == "cuda":
        return torch.cuda.device_count()
    return 0


# ---------------------------------------------------------------------------
# AMP
# ---------------------------------------------------------------------------

def autocast(dtype: torch.dtype = torch.bfloat16, enabled: bool = True):
    """autocast 上下文管理器。

    NPU/CUDA 下等价于 torch.autocast(device_type=..., dtype=...)；
    CPU 下默认关闭（返回 nullcontext），避免无意义的 overhead。
    """
    device_type = get_device_type()
    if device_type == "cpu" or not enabled:
        return nullcontext()
    return torch.autocast(device_type=device_type, dtype=dtype)


def get_grad_scaler(enabled: bool = True) -> torch.amp.GradScaler:
    """返回对应设备的 GradScaler。

    bf16 训练通常不需要 loss scaling，传 enabled=False 即可得到 no-op scaler；
    CPU 上强制 disabled（torch 的 GradScaler 只支持 cuda/npu 等加速器）。
    """
    device_type = get_device_type()
    if device_type == "cpu":
        enabled = False
    return torch.amp.GradScaler(device_type, enabled=enabled)


# ---------------------------------------------------------------------------
# 运行时杂项
# ---------------------------------------------------------------------------

def empty_cache() -> None:
    device_type = get_device_type()
    if device_type == "npu":
        torch.npu.empty_cache()
    elif device_type == "cuda":
        torch.cuda.empty_cache()


def synchronize() -> None:
    device_type = get_device_type()
    if device_type == "npu":
        torch.npu.synchronize()
    elif device_type == "cuda":
        torch.cuda.synchronize()


def max_memory_allocated() -> int:
    """峰值显存（字节），CPU 返回 0。"""
    device_type = get_device_type()
    if device_type == "npu":
        return torch.npu.max_memory_allocated()
    if device_type == "cuda":
        return torch.cuda.max_memory_allocated()
    return 0


def manual_seed_all(seed: int) -> None:
    """对 python / numpy / torch / 设备同时播种。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device_type = get_device_type()
    if device_type == "npu":
        torch.npu.manual_seed_all(seed)
    elif device_type == "cuda":
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 分布式
# ---------------------------------------------------------------------------

def get_distributed_backend() -> str:
    """init_process_group 应使用的 backend：NPU→hccl，CUDA→nccl，CPU→gloo。"""
    device_type = get_device_type()
    return {"npu": "hccl", "cuda": "nccl", "cpu": "gloo"}[device_type]


def get_visible_devices_env_var() -> str:
    """当前平台对应的可见设备环境变量名。"""
    device_type = get_device_type()
    if device_type == "npu":
        return "ASCEND_RT_VISIBLE_DEVICES"
    if device_type == "cuda":
        return "CUDA_VISIBLE_DEVICES"
    return ""


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"torch version        : {torch.__version__}")
    print(f"torch_npu installed  : {_HAS_TORCH_NPU}")
    print(f"npu available        : {is_npu_available()}")
    print(f"cuda available       : {is_cuda_available()}")
    print(f"device type          : {get_device_type()}")
    print(f"device               : {get_device()}")
    print(f"device count         : {device_count()}")
    print(f"distributed backend  : {get_distributed_backend()}")

    x = torch.randn(4, 4, device=get_device())
    with autocast():
        y = x @ x
    print(f"smoke test           : matmul on {y.device} OK")
