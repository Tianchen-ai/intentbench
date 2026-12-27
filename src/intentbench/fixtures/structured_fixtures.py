"""Generators for the submitted full-size CPU calls."""

import torch


def fp8_e5m2_gemm():
    return tuple(torch.randn(1024, 1024, dtype=torch.float16).to(torch.float8_e5m2) for _ in range(2))


def causal_conv1d_backward():
    x = torch.randn(8, 2048, 4096, dtype=torch.float16) * 0.5
    return x, torch.randn(2048, 4, dtype=torch.float16) * 0.1, torch.randn_like(x) * 0.05


def dropout_residual_rms_norm():
    x = torch.randn(4096, 4096, dtype=torch.bfloat16) * 0.5
    residual = torch.randn_like(x) * 0.5
    weight = torch.randn(4096, dtype=x.dtype)
    return (
        x,
        residual,
        weight,
        torch.randn_like(x) * 0.25,
        torch.randn_like(x) * 0.25,
        17,
        0.9,
        1 / 0.9,
        1 / 4096,
        1e-6,
        1.0,
    )


def barrier_option_paths():
    return 17, 100.0, 95.0, 150.0, 0.0002, 0.01


def mhc_pre():
    factors = 1 + torch.arange(4).mul(0.01).view(1, -1, 1)
    x = (torch.randn(2048, 4, 4096) * factors).bfloat16()
    weight = (torch.randn(24, 4, 4096) * 1e-4 * factors).flatten(1)
    return x, weight, torch.randn(3) * 0.1, torch.randn(24) * 0.1


def linear_attention_forward():
    return (*[torch.randn(1, 2048, 16, 128, dtype=torch.float16) for _ in range(3)], 128**-0.5)


def linear_attention_backward():
    q, k, v, scale = linear_attention_forward()
    return q, k, v, torch.randn_like(v), scale


def conv2d_nhwc():
    return torch.randn(32, 128, 128, 256, dtype=torch.float16), torch.randn(
        3, 3, 256, 512, dtype=torch.float16
    )


def dequant_bf16_fp4():
    return torch.randn(4096, 4096, dtype=torch.bfloat16) * 0.125, torch.randint(
        256, (4096, 2048), dtype=torch.uint8
    )


def deepgemm_fp8_2xacc():
    left = torch.randn(4096, 4096, dtype=torch.bfloat16).view(4096, 32, 128)
    lm = left.abs().float().amax(2).clamp_min(1e-4)
    right = torch.randn(4096, 4096, dtype=torch.bfloat16).view(32, 128, 32, 128)
    rm = right.abs().float().amax((1, 3), keepdim=True).clamp_min(1e-4)
    return (
        (left * (448.0 / lm[:, :, None])).to(torch.float8_e4m3fn),
        (right * (448.0 / rm)).to(torch.float8_e4m3fn).view(4096, 32, 128),
        lm / 448.0,
        (rm / 448.0).view(32, 32),
    )


def block_sparse_gemm():
    a = torch.randn(4096, 4096, dtype=torch.float16)
    return a, torch.randn_like(a), (torch.rand(32, 32, 128) > 0.5).byte()


def sparse_2to4_gemm():
    from ..references.pytorch_cpu import make_sparse_2to4_inputs

    return (*make_sparse_2to4_inputs(8192, 8192), torch.randn(8192, 14336, dtype=torch.float16))
