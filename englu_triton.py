"""
englu_triton.py -- the EnGLU gate as fused Triton kernels.

    y = v * gate(logits)
    gate = gamma_g * G * (tanh(z) + 1) * z * softmax(logsigmoid(alpha_g * z))
    z    = logits normalised to RMS 1 within each group of G

WHY. The eager gate is ~20 elementwise kernels, each reading and writing a full
hidden-size fp32 tensor through DRAM; it is memory-bound, so it costs far more
than its arithmetic (bench_glu.py: ~3x SwiGLU's step time at d=1024). Here one
kernel reads logits and v once (fp16), keeps every intermediate in registers,
and writes y once. The backward recomputes the gate the same way and writes
dlogits, dv and per-row partial sums for dalpha / dgamma -- no fp32
hidden-size temporaries exist at any point.

LAYOUT. The last dim (hidden) is split into groups of G contiguous elements;
every group of every token is one "row" of length G. A program handles
BLOCK_R rows. Row r belongs to group (r % num_groups), which indexes
alpha/gamma. G must be a power of two (tl.arange) -- 32 in every config here,
which is also one warp.

Same math as englu.EnGLUGate / solux._EnGLUGateFn; the only numerical
difference is that v * gate is formed in fp32 before the cast to v's dtype,
where the eager code casts the gate to v's dtype first.
"""

import torch
import triton
import triton.language as tl

EPS = 1e-6           # the eps of the per-group RMS norm, as in the eager gate


@triton.jit
def _tanh(x):
    # tanh(x) = sign(x) (1 - e) / (1 + e), e = exp(-2|x|): no overflow.
    e = tl.exp(-2.0 * tl.abs(x))
    t = (1.0 - e) / (1.0 + e)
    return tl.where(x >= 0, t, -t)


@triton.jit
def _logsigmoid(x):
    # min(x, 0) - log(1 + exp(-|x|)): stable for either sign.
    return tl.minimum(x, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(x)))


@triton.jit
def _gate_parts(x, a, c, eps, G: tl.constexpr):
    """Recompute everything the gate needs from one (BLOCK_R, G) fp32 tile."""
    r = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / G + eps)       # (BLOCK_R,)
    z = x * r[:, None]
    u = a[:, None] * z
    s = _logsigmoid(u)
    s = s - tl.max(s, axis=1)[:, None]
    e = tl.exp(s)
    p = e / tl.sum(e, axis=1)[:, None]                       # softmax over G
    t = _tanh(z)
    q = G * (t + 1.0) * z                                    # gate = c * q * p
    return r, z, u, p, t, q


@triton.jit
def _englu_fwd(L, V, A, C, Y, n_rows, n_groups, eps,
               G: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < n_rows
    offs = rows[:, None] * G + tl.arange(0, G)[None, :]
    m = rmask[:, None]
    x = tl.load(L + offs, mask=m, other=0.0).to(tl.float32)
    v = tl.load(V + offs, mask=m, other=0.0).to(tl.float32)
    grp = rows % n_groups
    a = tl.load(A + grp, mask=rmask, other=0.0).to(tl.float32)
    c = tl.load(C + grp, mask=rmask, other=0.0).to(tl.float32)
    r, z, u, p, t, q = _gate_parts(x, a, c, eps, G)
    gate = c[:, None] * q * p
    tl.store(Y + offs, (v * gate).to(Y.dtype.element_ty), mask=m)


@triton.jit
def _englu_bwd(L, V, A, C, DY, DL, DV, DA, DC, n_rows, n_groups, eps,
               G: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < n_rows
    offs = rows[:, None] * G + tl.arange(0, G)[None, :]
    m = rmask[:, None]
    x = tl.load(L + offs, mask=m, other=0.0).to(tl.float32)
    v = tl.load(V + offs, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(DY + offs, mask=m, other=0.0).to(tl.float32)
    grp = rows % n_groups
    a = tl.load(A + grp, mask=rmask, other=0.0).to(tl.float32)
    c = tl.load(C + grp, mask=rmask, other=0.0).to(tl.float32)
    r, z, u, p, t, q = _gate_parts(x, a, c, eps, G)
    cc = c[:, None]

    tl.store(DV + offs, (dy * (cc * q * p)).to(DV.dtype.element_ty), mask=m)
    dg = dy * v                                   # grad wrt the gate
    dh = dg * p                                   # gate = h * p, h = c * q
    dp = dg * cc * q
    sig_neg_u = 1.0 / (1.0 + tl.exp(u))           # d logsigmoid(u)/du
    du = p * (dp - tl.sum(p * dp, axis=1)[:, None]) * sig_neg_u
    dz = dh * cc * G * (t + 1.0 + z * (1.0 - t * t)) + a[:, None] * du
    dx = r[:, None] * (dz - z * (tl.sum(dz * z, axis=1) / G)[:, None])
    tl.store(DL + offs, dx.to(DL.dtype.element_ty), mask=m)
    # Per-row partials; summed per group on the host (rows -> groups).
    tl.store(DA + rows, tl.sum(du * z, axis=1), mask=rmask)
    tl.store(DC + rows, tl.sum(dh * q, axis=1), mask=rmask)


_BLOCK_R = 32
_NUM_WARPS = 4


def _geometry(x, G):
    if G & (G - 1):
        raise ValueError(f"group size G={G} must be a power of two")
    H = x.shape[-1]
    if H % G:
        raise ValueError(f"hidden size {H} is not a multiple of G={G}")
    return x.numel() // G, H // G                  # n_rows, n_groups


class EnGLUGateTriton(torch.autograd.Function):
    """y = v * gate(logits), fused. Saves only logits and v (fp16)."""

    @staticmethod
    def forward(ctx, logits, v, alpha, gamma, G):
        if logits.shape != v.shape:
            raise ValueError(f"logits {tuple(logits.shape)} and v "
                             f"{tuple(v.shape)} must match")
        logits, v = logits.contiguous(), v.contiguous()
        alpha, gamma = alpha.contiguous(), gamma.contiguous()
        n_rows, n_groups = _geometry(logits, G)
        if alpha.numel() != n_groups or gamma.numel() != n_groups:
            raise ValueError(f"alpha/gamma need {n_groups} entries, got "
                             f"{alpha.numel()}/{gamma.numel()}")
        y = torch.empty_like(v)
        grid = (triton.cdiv(n_rows, _BLOCK_R),)
        _englu_fwd[grid](logits, v, alpha, gamma, y, n_rows, n_groups, EPS,
                         G=G, BLOCK_R=_BLOCK_R, num_warps=_NUM_WARPS)
        ctx.save_for_backward(logits, v, alpha, gamma)
        ctx.G = G
        return y

    @staticmethod
    def backward(ctx, dy):
        logits, v, alpha, gamma = ctx.saved_tensors
        G = ctx.G
        dy = dy.contiguous()
        n_rows, n_groups = _geometry(logits, G)
        dl = torch.empty_like(logits)
        dv = torch.empty_like(v)
        da = torch.empty(n_rows, device=logits.device, dtype=torch.float32)
        dc = torch.empty(n_rows, device=logits.device, dtype=torch.float32)
        grid = (triton.cdiv(n_rows, _BLOCK_R),)
        _englu_bwd[grid](logits, v, alpha, gamma, dy, dl, dv, da, dc,
                         n_rows, n_groups, EPS,
                         G=G, BLOCK_R=_BLOCK_R, num_warps=_NUM_WARPS)
        dalpha = da.view(-1, n_groups).sum(0).to(alpha.dtype)
        dgamma = dc.view(-1, n_groups).sum(0).to(gamma.dtype)
        return dl, dv, dalpha, dgamma, None


def englu_gated(logits, v, alpha, gamma, G):
    """Functional form: y = v * gate(logits), fused forward and backward."""
    return EnGLUGateTriton.apply(logits, v, alpha, gamma, G)


# -----------------------------------------------------------------------------
# SwiGLU, fused the same way: y = v * silu(g)
# -----------------------------------------------------------------------------
# Eager SwiGLU is two kernels (silu, then the multiply) and keeps g, silu(g) and
# v for backward. Fused: one pass reads g and v, writes y; the backward reads
# g, v, dy and writes dg, dv. Purely elementwise -- no groups, no reductions.
#
#   s = g * sigmoid(g)                        dv = dy * s
#   ds/dg = sigmoid(g) (1 + g (1 - sigmoid(g)))   dg = dy * v * ds/dg

_SWIGLU_BLOCK = 1024


@triton.jit
def _swiglu_fwd(G_, V, Y, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(G_ + offs, mask=m, other=0.0).to(tl.float32)
    v = tl.load(V + offs, mask=m, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    tl.store(Y + offs, (v * g * sig).to(Y.dtype.element_ty), mask=m)


@triton.jit
def _swiglu_bwd(G_, V, DY, DG, DV, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    g = tl.load(G_ + offs, mask=m, other=0.0).to(tl.float32)
    v = tl.load(V + offs, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(DY + offs, mask=m, other=0.0).to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    tl.store(DV + offs, (dy * g * sig).to(DV.dtype.element_ty), mask=m)
    dg = dy * v * sig * (1.0 + g * (1.0 - sig))
    tl.store(DG + offs, dg.to(DG.dtype.element_ty), mask=m)


class SwiGLUTriton(torch.autograd.Function):
    """y = v * silu(g), fused. Saves only g and v."""

    @staticmethod
    def forward(ctx, g, v):
        if g.shape != v.shape:
            raise ValueError(f"g {tuple(g.shape)} and v {tuple(v.shape)} must match")
        g, v = g.contiguous(), v.contiguous()
        y = torch.empty_like(v)
        n = g.numel()
        _swiglu_fwd[(triton.cdiv(n, _SWIGLU_BLOCK),)](g, v, y, n,
                                                      BLOCK=_SWIGLU_BLOCK)
        ctx.save_for_backward(g, v)
        return y

    @staticmethod
    def backward(ctx, dy):
        g, v = ctx.saved_tensors
        dy = dy.contiguous()
        dg = torch.empty_like(g)
        dv = torch.empty_like(v)
        n = g.numel()
        _swiglu_bwd[(triton.cdiv(n, _SWIGLU_BLOCK),)](g, v, dy, dg, dv, n,
                                                      BLOCK=_SWIGLU_BLOCK)
        return dg, dv


def swiglu_gated(g, v):
    """Functional form: y = v * silu(g), fused forward and backward."""
    return SwiGLUTriton.apply(g, v)


class Swiglu_triton(torch.nn.Module):
    """SwiGLU FFN with the fused Triton gate. Same parameters as englu.Swiglu
    (including its biases, so state dicts load either way)."""

    def __init__(self, latent_dim, hidden_dim=None, bias=True):
        super().__init__()
        self.latent_dim = latent_dim
        if hidden_dim is None:
            # 8/3 x latent gives a 3-matrix GLU the parameter count of a 2-matrix 4x MLP
            hidden_dim = round(8 * latent_dim / 3)
        self.hidden_dim = hidden_dim
        self.gate = torch.nn.Linear(latent_dim, hidden_dim, bias=bias)
        self.value = torch.nn.Linear(latent_dim, hidden_dim, bias=bias)
        self.proj = torch.nn.Linear(hidden_dim, latent_dim, bias=bias)

    def forward(self, x):
        return self.proj(swiglu_gated(self.gate(x), self.value(x)))


class EnGLU_triton(torch.nn.Module):
    """EnGLU FFN with the fused Triton gate. Same parameters as englu.EnGLU."""

    def __init__(self, latent_dim, hidden_dim=None, group_size=32,
                 alpha_init=0.2, gamma_init=0.4):
        super().__init__()
        if hidden_dim is None:
            # 8/3 x latent, rounded to a whole number of groups
            hidden_dim = round(8 * latent_dim / 3 / group_size) * group_size
        assert hidden_dim % group_size == 0
        num_groups = hidden_dim // group_size

        self.group_size = group_size
        self.gate = torch.nn.Linear(latent_dim, hidden_dim, bias=False)
        self.value = torch.nn.Linear(latent_dim, hidden_dim, bias=False)
        self.proj = torch.nn.Linear(hidden_dim, latent_dim, bias=False)
        self.alpha = torch.nn.Parameter(torch.full((num_groups,), float(alpha_init)))
        self.gamma = torch.nn.Parameter(torch.full((num_groups,), float(gamma_init)))

    def forward(self, x):
        y = englu_gated(self.gate(x), self.value(x),
                        self.alpha, self.gamma, self.group_size)
        return self.proj(y)
