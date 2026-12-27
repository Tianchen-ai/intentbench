"""Handwritten attention controls with a shared set of launch choices.

The split implementation consumes the natural log normalizer returned by
Flash Attention, so the second pass needs no online maximum or merge.
"""

from __future__ import annotations

import itertools
import os
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _add2(z, x, zz, xx):
    return z + zz, x + xx


@triton.jit
def _add3(h, p, t, hh, pp, tt):
    return h + hh, p + pp, t + tt


@triton.jit
def _add4(z, h, p, t, zz, hh, pp, tt):
    return z + zz, h + hh, p + pp, t + tt


@triton.jit
def _add5(z, h, p, t, s, zz, hh, pp, tt, ss):
    return z + zz, h + hh, p + pp, t + tt, s + ss


@triton.jit
def _tiles(
    q,
    K,
    V,
    scale,
    lo,
    hi,
    i,
    d,
    center,
    mass,
    moment,
    pairs,
    triples,
    observed,
    lower,
    upper,
    weighted,
    N: tl.constexpr,
    D: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
    BOUNDARY: tl.constexpr,
    FIELDS: tl.constexpr,
):
    for start in range(lo, hi, BK):
        j = start + tl.arange(0, BK)
        at = j[:, None] * D + d[None, :]
        if BOUNDARY:
            key = tl.load(K + at, j[:, None] < N, 0.0)
        else:
            key = tl.load(K + at)
        score = tl.dot(q, tl.trans(key)) * (scale * 1.4426950408889634)
        if BOUNDARY:
            visible = (j[None, :] <= i[:, None]) & (j[None, :] < N)
            score = tl.where(visible, score, -float("inf"))
        if not SPLIT:
            nxt = tl.maximum(center, tl.max(score, 1))
            delta = center - nxt
            alpha = tl.exp2(delta)
            center = nxt
        shift = score - center[:, None]
        w = tl.exp2(shift)
        if BOUNDARY:
            shift = tl.where(visible, shift, 0.0)
        if SPLIT:
            if FIELDS == 1:
                moment += tl.sum(w * shift, 1)
            elif FIELDS == 2:
                pairs += tl.sum(w * w, 1)
            elif FIELDS == 15:
                w2 = w * w
                inside = (lower <= j) & (j < upper)
                h, p, t, s = tl.reduce((w * shift, w2, w2 * w, tl.where(inside[None, :], w, 0.)), 1, _add4)
                moment += h
                pairs += p
                triples += t
                observed += s
            else:
                w2 = w * w
                h, p, t = tl.reduce((w * shift, w2, w2 * w), 1, _add3)
                moment += h
                pairs += p
                triples += t
        else:
            if FIELDS == 1:
                z, h = tl.reduce((w, w * shift), 1, _add2)
            elif FIELDS == 2:
                z, p = tl.reduce((w, w * w), 1, _add2)
            elif FIELDS == 15:
                w2 = w * w
                inside = (lower <= j) & (j < upper)
                z, h, p, t, s = tl.reduce((w, w * shift, w2, w2 * w, tl.where(inside[None, :], w, 0.)), 1, _add5)
                observed = alpha * observed + s
            else:
                w2 = w * w
                z, h, p, t = tl.reduce((w, w * shift, w2, w2 * w), 1, _add4)
            if FIELDS != 2:
                offset = tl.where(mass > 0.0, delta, 0.0)
                moment = alpha * (moment + offset * mass) + h
            mass = alpha * mass + z
            if FIELDS != 1:
                pairs = (alpha * alpha) * pairs + p
            if FIELDS >= 7:
                triples = (alpha * alpha * alpha) * triples + t
            if BOUNDARY:
                value = tl.load(V + at, j[:, None] < N, 0.0)
            else:
                value = tl.load(V + at)
            weighted = tl.dot(w.to(tl.float16), value, weighted * alpha[:, None])
    return center, mass, moment, pairs, triples, observed, weighted


@triton.jit
def _profile(
    Q,
    K,
    V,
    Lse,
    Y,
    H,
    P,
    T,
    Selected,
    scale,
    lower,
    upper,
    LSE_STRIDE: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
    FIELDS: tl.constexpr,
):
    head = tl.program_id(1)
    begin = tl.program_id(0) * BQ
    i = begin + tl.arange(0, BQ)
    d = tl.arange(0, D)
    row = head * N + i
    dst = row[:, None] * D + d[None, :]
    q = tl.load(Q + dst, i[:, None] < N, 0.0)
    k = K + head * N * D
    v = V + head * N * D
    if SPLIT:
        center = tl.load(Lse + head * LSE_STRIDE + i, i < N, 0.0) * 1.4426950408889634
    else:
        center = tl.full((BQ,), -float("inf"), tl.float32)
    mass = tl.zeros((BQ,), tl.float32)
    moment = tl.zeros((BQ,), tl.float32)
    pairs = tl.zeros((BQ,), tl.float32)
    triples = tl.zeros((BQ,), tl.float32)
    observed = tl.zeros((BQ,), tl.float32)
    weighted = tl.zeros((BQ, D), tl.float32)
    border = (begin // BK) * BK
    center, mass, moment, pairs, triples, observed, weighted = _tiles(
        q,
        k,
        v,
        scale,
        0,
        border,
        i,
        d,
        center,
        mass,
        moment,
        pairs,
        triples,
        observed,
        lower,
        upper,
        weighted,
        N,
        D,
        BK,
        SPLIT,
        False,
        FIELDS,
    )
    center, mass, moment, pairs, triples, observed, weighted = _tiles(
        q,
        k,
        v,
        scale,
        border,
        tl.minimum(N, begin + BQ),
        i,
        d,
        center,
        mass,
        moment,
        pairs,
        triples,
        observed,
        lower,
        upper,
        weighted,
        N,
        D,
        BK,
        SPLIT,
        True,
        FIELDS,
    )
    if SPLIT:
        entropy = -moment * 0.6931471805599453
    else:
        tl.store(Y + dst, weighted / mass[:, None], i[:, None] < N)
        entropy = tl.log(mass) - (moment / mass) * 0.6931471805599453
        pairs = pairs / (mass * mass)
        triples = triples / (mass * mass * mass)
        if FIELDS == 15:
            observed = observed / mass
    if FIELDS != 2:
        tl.store(H + row, entropy, i < N)
    if FIELDS != 1:
        tl.store(P + row, pairs, i < N)
    if FIELDS >= 7:
        tl.store(T + row, triples, i < N)
    if FIELDS == 15:
        tl.store(Selected + row, observed, i < N)


def prepare(inputs, *, split, tune, outputs=(0, 1, 2, 3)):
    """Use the same tile search for the single traversal and the statistics pass."""
    from ..harness import attach_device_call
    from ..model import PreparedCall, UnsupportedSignature

    q, k, v, scale, *interval = inputs
    if len(interval) != (2 if 4 in outputs else 0):
        raise ValueError("supply two bounds only for an observed interval")
    lower, upper = interval or (0, 0)
    batch, heads, n, d = q.shape
    if d not in (64, 128) or not all(
        a.dtype == torch.float16 and a.shape == q.shape and a.is_contiguous()
        and a.is_cuda and a.device == q.device for a in (q, k, v)
    ):
        raise UnsupportedSignature("handwritten controls require contiguous FP16 CUDA self-attention")
    candidates = [(64, 64, 4, 2)]
    if tune:
        candidates = [(m, r, w, s) for (m, r), w, s in itertools.product(
            [(64, 64), (64, 128), (128, 64)], (4, 8), (2, 3))]
    options = [triton.Config(dict(BQ=m, BK=r), num_warps=w, num_stages=s)
               for m, r, w, s in candidates]
    kernel = triton.autotune(configs=options, key=["N", "D"])(_profile)
    fields = {(0, 1): 1, (0, 2): 2, (0, 1, 2, 3): 7, (0, 1, 2, 3, 4): 15}[outputs]
    stats = tuple(torch.full(q.shape[:-1], torch.nan, device=q.device, dtype=torch.float32)
                  if i in outputs else None for i in range(1, 5))
    visible = tuple(x for x in stats if x is not None)
    output = None if split else torch.full_like(q, torch.nan)
    metadata = {"strategy": "flash_then_statistics" if split else "single_traversal",
                "candidates": candidates, "output_indices": outputs}

    def grid(meta):
        return triton.cdiv(n, meta["BQ"]), batch * heads

    def launch(*, precompile=False):
        nonlocal output
        # The statistics pass consumes the exact FP32 LSE produced by Flash.
        # Both launches are inside each timed call.
        if split:
            output, normalizer, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
                q, k, v, 0.0, True, False, scale=scale
            )
            if (normalizer.dtype != torch.float32 or normalizer.shape[:2] != (batch, heads)
                    or normalizer.shape[2] < n or normalizer.stride(2) != 1
                    or normalizer.stride(0) != heads * normalizer.stride(1)):
                raise ValueError("unexpected Flash logsumexp layout")
        else:
            normalizer = None
        args = (q, k, v, normalizer, output, *stats, scale, lower, upper,
                normalizer.stride(1) if split else 0, n, d)
        if precompile:
            for cfg in options:
                try:
                    _profile.warmup(*args, grid=grid, SPLIT=split, FIELDS=fields, **cfg.all_kwargs())
                except triton.runtime.errors.OutOfResources:
                    # Autotuner records infeasible native launches independently.
                    continue
        else:
            kernel[grid](*args, SPLIT=split, FIELDS=fields)

    def compile_first():
        from ..harness.timing import tuning_window
        start = time.perf_counter()
        if tune and os.environ.get("GPU_WINDOW_SOCKET"):
            launch(precompile=True)
            torch.cuda.synchronize(q.device)
        with tuning_window(q.device, metadata):
            launch()
            torch.cuda.synchronize(q.device)
        choice = kernel.best_config if tune else options[0]
        metadata.update(first_launch_s=time.perf_counter() - start,
                        selected={**choice.kwargs, "num_warps": choice.num_warps,
                                  "num_stages": choice.num_stages})

    def reset():
        for value in visible:
            value.fill_(torch.nan)
        if not split:
            output.fill_(torch.nan)

    return attach_device_call(PreparedCall(launch, lambda: (output, *visible), compile=compile_first,
                              reset=reset, device=str(q.device), metadata=metadata, replayable=True))
