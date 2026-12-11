"""Device selection that works on CUDA, Huawei Ascend (NPU) and CPU.

Ascend support needs torch_npu installed and the CANN toolkit present.
Nothing else in this project is CUDA-specific, so switching is a flag.
"""
import contextlib
import torch


def available_devices():
    out = ["cpu"]
    if torch.cuda.is_available():
        out.append("cuda")
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            out.append("npu")
    except Exception:
        pass
    return out


def resolve_device(name=None):
    """Pick a device. name may be 'cuda', 'npu', 'cpu' or 'auto'."""
    if name and name != "auto":
        if name == "cuda" and not torch.cuda.is_available():
            raise SystemExit("cuda requested but torch.cuda.is_available() is False")
        if name == "npu":
            import torch_npu  # noqa: F401
            if not torch.npu.is_available():
                raise SystemExit("npu requested but torch.npu.is_available() is False")
        return name
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            return "npu"
    except Exception:
        pass
    return "cpu"


def autocast_ctx(device, enabled):
    """bf16 autocast on cuda/npu, no-op on cpu."""
    if not enabled:
        return contextlib.nullcontext()
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if device == "npu":
        return torch.autocast("npu", dtype=torch.bfloat16)
    return contextlib.nullcontext()
