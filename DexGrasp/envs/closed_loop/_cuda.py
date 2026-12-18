"""Compile the cooperative FP64 solver once per CUDA context, outside capture."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

from cuda.bindings import driver, nvrtc


def _checked(result):
    err, *values = result
    if int(err) != 0:
        raise RuntimeError(f"Sharpa CUDA error {err!r}")
    return values[0] if values else None


def compile_ptx(arch, capacity=2048):
    here = Path(__file__).parent
    source = (here / "grasp.cu").read_bytes()
    header = (here / "cone.h").read_bytes()
    prog = _checked(nvrtc.nvrtcCreateProgram(source, b"grasp.cu", 1, [header], [b"cone.h"]))
    try:
        options = [f"-DCONTACT_CAPACITY={capacity}".encode(), b"--std=c++17", b"--device-as-default-execution-space",
                   f"--gpu-architecture=compute_{arch}".encode()]
        status = nvrtc.nvrtcCompileProgram(prog, len(options), options)
        if int(status[0]):
            log = b" " * _checked(nvrtc.nvrtcGetProgramLogSize(prog))
            _checked(nvrtc.nvrtcGetProgramLog(prog, log))
            raise RuntimeError(log.decode(errors="replace"))
        image = b" " * _checked(nvrtc.nvrtcGetPTXSize(prog))
        _checked(nvrtc.nvrtcGetPTX(prog, image))
        return image
    finally:
        _checked(nvrtc.nvrtcDestroyProgram(prog))


@lru_cache(maxsize=None)
def kernels(context, arch, capacity):
    module = _checked(driver.cuModuleLoadData(compile_ptx(arch, capacity)))
    functions = {name: _checked(driver.cuModuleGetFunction(module, name.encode()))
                 for name in ("initialize", "collect", "feedback", "wide_feedback", "large_feedback")}
    _checked(driver.cuFuncSetAttribute(
        functions["wide_feedback"],
        driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536))
    return functions


def launch(function, stream, blocks, buffers, integers, *, shared=0, threads=32):
    args = tuple(a.ptr for a in buffers) + tuple(map(int, integers))
    types = (ct.c_void_p,) * len(buffers) + (ct.c_int,) * len(integers)
    _checked(driver.cuLaunchKernel(function, blocks, 1, 1, threads, 1, 1, shared,
                                   stream.cuda_stream, (args, types), 0))
