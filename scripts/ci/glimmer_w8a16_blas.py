"""Private cuBLAS controls for the guarded W8A16 component child only."""
from __future__ import annotations

import ctypes as ct
from contextlib import contextmanager
import os

from scripts.ci import glimmer_nvfp4_components as metrics

SCRIPT = 'scripts/ci/glimmer_w8a16_blas.py'
# PyTorch 2.11 CublasHandlePool.cpp parses :4096:8 in KiB.
WORKSPACE = 4096 * 8 * 1024
STRICT = 16  # CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION
STRIDED, SINGLE, FP32 = 'cublasGemmStridedBatchedEx', 'cublasGemmEx', 'cublasSgemm_v2'
PTR, I, LL = ct.c_void_p, ct.c_int, ct.c_longlong


def settings(packed):
    # The dense BF16 projections must remain strict even on the final arm.
    api = FP32 if packed else SINGLE
    mode = 0 if packed else STRICT
    return dict(
        strided=(STRIDED, 0, STRICT, 'chunks'),
        single=(SINGLE, 0, STRICT, 'chunks'),
        **({'sgemm': (FP32, 0, STRICT, 'chunks')} if packed else {}),
        workspace=(api, WORKSPACE, STRICT, 'chunks'),
        **({'default_math': (FP32, WORKSPACE, 0, 'chunks')} if packed else {}),
        full=(api, WORKSPACE, mode, 'full'),
    )


def _loaded(module):
    # Use only CUDA 13 DLLs already mapped by the pinned Torch child. No
    # path from a request, environment variable or model enters DLL lookup.
    lookup = ct.WinDLL('kernel32', use_last_error=True).GetModuleHandleW
    lookup.argtypes, lookup.restype = [ct.c_wchar_p], PTR
    handle = lookup(module)
    if not handle:
        raise RuntimeError(f'Torch did not load {module}')
    return ct.WinDLL(module, handle=handle)


def _call(lib, name, types, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = types, I
    if len(types) != len(args):
        raise ValueError('invalid CUDA argument count')
    status = fn(*args)
    if status:
        raise RuntimeError(f'{name} returned {status}')


@contextmanager
def handles(q):
    """Own a nonblocking stream, a handle and scratch through the last launch."""
    if (os.name != 'nt' or q.torch.version.cuda != '13.0'
            or os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8'
            or os.environ.get('NVIDIA_TF32_OVERRIDE') != '0'
            or q.torch.backends.cuda.matmul.allow_tf32
            or q.torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction):
        raise ValueError('wrong W8A16 projection environment')
    blas, runtime = _loaded('cublas64_13.dll'), _loaded('cudart64_13.dll')
    stream, handle = PTR(), PTR()
    _call(runtime, 'cudaStreamCreateWithFlags', [PTR, ct.c_uint], ct.byref(stream), 1)
    try:
        _call(blas, 'cublasCreate_v2', [PTR], ct.byref(handle))
        try:
            version = I()
            _call(blas, 'cublasGetVersion_v2', [PTR, PTR], handle, ct.byref(version))
            _call(blas, 'cublasSetStream_v2', [PTR, PTR], handle, stream)
            workspace = q.torch.empty(WORKSPACE, dtype=q.torch.uint8, device=q.DEVICE)
            yield (blas, runtime, stream, handle, workspace), version.value
        finally:
            _call(blas, 'cublasDestroy_v2', [PTR], handle)
    finally:
        _call(runtime, 'cudaStreamDestroy', [PTR], stream)


def _gemm(blas, handle, api, x, w, y, packed):
    # Row-major x @ w.T is column-major w.T @ x. The Ex signatures here
    # follow CUDA 13 cublas_api.h, including 64-bit strides in elements.
    n, k = x.shape
    m = w.shape[0]
    one, zero = ct.c_float(1), ct.c_float(0)
    common = [PTR, I, I, I, I, I, PTR]
    args = [handle, 1, 0, m, n, k, ct.byref(one)]  # OP_T, OP_N
    a, b, c = w.data_ptr(), x.data_ptr(), y.data_ptr()
    if api == FP32:
        if not packed:
            raise ValueError('SGEMM requires FP32 operands')
        _call(blas, api, common + [PTR, I, PTR, I, PTR, PTR, I], *args, a, k, b, k, ct.byref(zero), c, m)
        return
    dtype = 0 if packed else 14  # CUDA_R_32F or CUDA_R_16BF
    plane = [PTR, I, I]
    compute, algo = 68, 99  # CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    if api == SINGLE:
        _call(blas, api, common + plane * 2 + [PTR] + plane + [I, I], *args,
              a, dtype, k, b, dtype, k, ct.byref(zero), c, dtype, m, compute, algo)
    elif api == STRIDED:
        plane.append(LL)
        _call(blas, api, common + plane * 2 + [PTR] + plane + [I, I, I], *args,
              a, dtype, k, m*k, b, dtype, k, n*k, ct.byref(zero), c, dtype, m, n*m, 1, compute, algo)
    else:
        raise ValueError('unknown projection API')


def project(q, owned, inputs, weight, chunks, packed):
    torch = q.torch
    if (inputs.ndim != 2 or weight.ndim != 2 or inputs.shape[1] != weight.shape[1]
            or sum(chunks) != inputs.shape[0] or any(n <= 0 for n in chunks)
            or any(not t.is_contiguous() or t.device != torch.device('cuda:0')
                   or t.dtype != (torch.float32 if packed else torch.bfloat16)
                   or not 0 < t.numel() < 2**31 for t in (inputs, weight))):
        raise ValueError('unexpected projection storage')
    blas, runtime, stream, handle, workspace = owned
    outputs = {}
    # The private stream reads only completed Torch operands and writes
    # exclusively to its new result. Keep every buffer live to synchronization.
    for label, (api, size, mode, schedule) in settings(packed).items():
        # SetStream resets user workspace. Rebind after it, never before.
        _call(blas, 'cublasSetStream_v2', [PTR, PTR], handle, stream)
        if size:
            _call(blas, 'cublasSetWorkspace_v2', [PTR, PTR, ct.c_size_t], handle, workspace.data_ptr(), size)
        _call(blas, 'cublasSetMathMode', [PTR, I], handle, mode)
        read_mode, read_stream = I(), PTR()
        _call(blas, 'cublasGetMathMode', [PTR, PTR], handle, ct.byref(read_mode))
        _call(blas, 'cublasGetStream_v2', [PTR, PTR], handle, ct.byref(read_stream))
        if read_mode.value != mode or read_stream.value != stream.value:
            raise ValueError('wrong private cuBLAS stream or math mode')
        out = torch.empty((len(inputs), len(weight)), dtype=inputs.dtype, device=inputs.device)
        torch.cuda.current_stream().synchronize()
        try:
            lengths = chunks if schedule == 'chunks' else [len(inputs)]
            for x, y in zip(inputs.split(lengths), out.split(lengths), strict=True):
                _gemm(blas, handle, api, x, weight, y, packed)
        finally:
            _call(runtime, 'cudaStreamSynchronize', [PTR], stream)
        outputs[label] = out
    return outputs


def comparisons(torch, start, matched, full, controls, predictors):
    def measure(a, b):
        return metrics.compare(torch, a, b, *a.shape, predictors)

    rows = {}
    previous = start
    for name, current in controls.items():
        rows[name] = dict(delta=measure(current, previous), matched=measure(current, matched), full=measure(current, full))
        previous = current
    return rows


def verify_controls(rows, layout, shape, predictors, initial, matched, full, initial_side='actual'):
    if not isinstance(rows, dict) or set(rows) != set(layout):
        raise ValueError('missing cuBLAS control')
    previous, side = initial, initial_side
    for key in layout:
        row = rows[key]
        if not isinstance(row, dict) or set(row) != {'delta', 'matched', 'full'}:
            raise ValueError('wrong cuBLAS comparison')
        for value in row.values():
            metrics.verify_metrics(value, *shape, predictors)
            if (not metrics.same_native(value, row['delta'])
                    or (metrics.same_side(value, 'actual', value, 'expected') and value['mismatched_values'])):
                raise ValueError('inconsistent cuBLAS result')
        if (not metrics.same_side(row['delta'], 'expected', previous, side)
                or not metrics.same_side(row['matched'], 'expected', matched, 'expected')
                or not metrics.same_side(row['full'], 'expected', full, 'expected')):
            raise ValueError('substituted cuBLAS operands')
        previous, side = row['delta'], 'actual'
