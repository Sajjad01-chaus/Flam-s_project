"""I use NVIDIA's CUDA Driver and NVRTC for the packed Qwen projection matrices."""

import ctypes as ct
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

Ptr = ct.c_void_p
Int = ct.c_int


def call(function: Any, *args: Any) -> None:
    status = function(*args)
    if status:
        raise RuntimeError(f"{function.__name__} returned {status}")


def compile_kernel() -> ct.Array[ct.c_char]:
    location = Path("nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll")
    library = next((Path(p) / location for p in sys.path if (Path(p) / location).is_file()), None)
    if not library:
        raise FileNotFoundError(f"Install nvidia-cuda-nvrtc-cu12 for Windows ({location})")
    with os.add_dll_directory(str(library.parent)):
        ct.WinDLL(str(library.with_name("nvrtc-builtins64_126.dll")))
        rtc = ct.WinDLL(str(library))
        program = Ptr()
        code = Path(__file__).with_name("project.cu").read_bytes()
        call(rtc.nvrtcCreateProgram, ct.byref(program), code, b"project.cu", 0, None, None)
        try:
            options = (ct.c_char_p * 1)(b"--gpu-architecture=compute_89")
            status = rtc.nvrtcCompileProgram(program, 1, options)
            size = ct.c_size_t()
            if status:
                call(rtc.nvrtcGetProgramLogSize, program, ct.byref(size))
                log = ct.create_string_buffer(size.value)
                call(rtc.nvrtcGetProgramLog, program, log)
                raise RuntimeError(log.value.decode())
            call(rtc.nvrtcGetPTXSize, program, ct.byref(size))
            ptx = ct.create_string_buffer(size.value)
            call(rtc.nvrtcGetPTX, program, ptx)
            return ptx
        finally:
            call(rtc.nvrtcDestroyProgram, ct.byref(program))


class Device:
    def __init__(self) -> None:
        self.driver = ct.WinDLL("nvcuda.dll")
        self.context, self.module, self.kernel = Ptr(), Ptr(), Ptr()
        d = self.driver
        call(d.cuInit, 0)
        call(d.cuDevicePrimaryCtxRetain, ct.byref(self.context), 0)
        call(d.cuCtxSetCurrent, self.context)
        call(d.cuModuleLoadData, ct.byref(self.module), compile_kernel())
        call(d.cuModuleGetFunction, ct.byref(self.kernel), self.module, b"project")
        self.buffer_bytes = 128 * 1024**2
        self.x, self.y = self.allocate(self.buffer_bytes), self.allocate(self.buffer_bytes)

    def allocate(self, size: int) -> Ptr:
        address = Ptr()
        call(self.driver.cuMemAlloc_v2, ct.byref(address), ct.c_size_t(size))
        return address

    def upload(self, data: np.ndarray) -> Ptr:
        if not data.flags.c_contiguous:
            raise ValueError("Expected contiguous weights")
        address = self.allocate(data.nbytes)
        call(self.driver.cuMemcpyHtoD_v2, address, Ptr(data.ctypes.data), ct.c_size_t(data.nbytes))
        return address

    def project(self, matrix: Ptr, x: torch.Tensor, rows: int, stride: int) -> torch.Tensor:
        cols = x.shape[-1]
        batch = x.numel() // cols
        if (x.dtype != torch.float32 or cols % 256 or stride not in (144, 210)
                or batch * max(cols, rows) * 4 > self.buffer_bytes):
            raise ValueError(f"Unsupported projection {batch=} {cols=} {rows=} {stride=}")
        x = x.contiguous()
        y = torch.empty((*x.shape[:-1], rows), dtype=torch.float32)
        params = [matrix, self.x, self.y, Int(rows), Int(cols), Int(batch), Int(stride)]
        pointers = (Ptr * len(params))(*(ct.addressof(v) for v in params))
        d = self.driver
        call(d.cuMemcpyHtoD_v2, self.x, Ptr(x.data_ptr()), ct.c_size_t(x.numel()*4))
        call(d.cuLaunchKernel, self.kernel, rows, (batch+7)//8, 1, 256, 1, 1, 0, None, pointers, None)
        call(d.cuMemcpyDtoH_v2, Ptr(y.data_ptr()), self.y, ct.c_size_t(y.numel()*4))
        return y
