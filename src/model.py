"""Cauliflower-0 model: a small DeepSeek-style decoder-only Transformer.

Reference architecture (public, documented):
    DeepSeek-V2 (2024) and DeepSeek-V3 (2024), DeepSeek-AI.
    https://arxiv.org/abs/2405.04434  (V2)
    https://arxiv.org/abs/2412.19437  (V3)

We keep the core components and scale them down to ~5.4M parameters:

    RMSNorm (pre-norm)
    MLA  - Multi-head Latent Attention      <- DeepSeek's signature design
    SwiGLU feed-forward
    RoPE - rotary position embedding
    bias-free linear layers
    tied input/output embeddings

We do NOT use MoE: mixture-of-experts only pays off with many experts and
enough tokens to route between them. At 5.4M parameters it would just add
noise. This is a dense configuration of a published architecture, not a new
architecture.

Conventions:
    B = batch size, T = sequence length, C = n_embd
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    # vocabulary / context
    vocab_size: int = 4096
    block_size: int = 256

    # transformer body
    n_layer: int = 6
    n_head: int = 4
    n_embd: int = 256

    # MLA dimensions
    #   kv_lora_rank      : d_c, the compressed KV latent
    #   qk_nope_head_dim  : per-head query/key dim WITHOUT rotary position
    #   qk_rope_head_dim  : shared rotary dim (one vector for all heads)
    #   v_head_dim        : per-head value dim
    kv_lora_rank: int = 128
    qk_nope_head_dim: int = 32
    qk_rope_head_dim: int = 32
    v_head_dim: int = 64

    # SwiGLU feed-forward
    intermediate_size: int = 688

    # regularization / numerics
    dropout: float = 0.0
    rms_norm_eps: float = 1e-6
    rope_base: float = 10000.0
    tie_embeddings: bool = True


class RMSNorm(nn.Module):
    """Root-mean-square norm. Same role as LayerNorm, no mean subtraction."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """RoPE: rotate q/k by an angle proportional to position.

    cos/sin are precomputed once for the whole block_size and sliced per call.
    """

    def __init__(self, dim: int, max_seq_len: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)           # (T, dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)    # (T, dim)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, seq_len: int):
        return self.cos[:seq_len], self.sin[:seq_len]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, T, H, D) ; cos/sin: (T, D) -> broadcast over batch and heads."""
    cos = cos[None, :, None, :].to(x.dtype)
    sin = sin[None, :, None, :].to(x.dtype)
    return x * cos + rotate_half(x) * sin


class MLA(nn.Module):
    """Multi-head Latent Attention (DeepSeek-V2 section 3).

    The trick: instead of caching full per-head K and V (2 * n_head * d_head),
    we cache a single compressed latent c_kv of size d_c. Each head's K and V
    are reconstructed from it by up-projections.

    Position information is NOT put into c_kv. It travels separately in a small
    shared vector k_rope (d_rope per token, same for all heads). This is the
    "decoupled RoPE" idea: compressing keys destroys relative-position
    structure, so RoPE is carried outside the compression.

    At training time the parameter count is close to plain MHA. The win shows
    up at inference: the KV cache is much smaller.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.d_c = cfg.kv_lora_rank
        self.d_nope = cfg.qk_nope_head_dim
        self.d_rope = cfg.qk_rope_head_dim
        self.d_v = cfg.v_head_dim
        self.dropout = cfg.dropout

        d = cfg.n_embd

        # queries (no LoRA for q at this size)
        self.w_qc = nn.Linear(d, self.n_head * self.d_nope, bias=False)
        self.w_qr = nn.Linear(d, self.d_rope, bias=False)

        # compressed KV path
        self.w_dkv = nn.Linear(d, self.d_c, bias=False)                  # down-project
        self.w_uk = nn.Linear(self.d_c, self.n_head * self.d_nope, bias=False)
        self.w_uv = nn.Linear(self.d_c, self.n_head * self.d_v, bias=False)

        # decoupled rotary key
        self.w_kr = nn.Linear(d, self.d_rope, bias=False)

        # output projection
        self.w_o = nn.Linear(self.n_head * self.d_v, d, bias=False)

        self.attn_dropout = nn.Dropout(cfg.dropout)
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool)),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        nh = self.n_head

        # ---- queries ----
        q_nope = self.w_qc(x).view(B, T, nh, self.d_nope)
        q_rope = self.w_qr(x).view(B, T, 1, self.d_rope)
        q_rope = apply_rope(q_rope, cos, sin).expand(B, T, nh, self.d_rope)
        q = torch.cat([q_nope, q_rope], dim=-1)          # (B,T,nh,d_nope+d_rope)

        # ---- keys / values from the latent ----
        c_kv = self.w_dkv(x)                              # (B,T,d_c)
        k_nope = self.w_uk(c_kv).view(B, T, nh, self.d_nope)
        v = self.w_uv(c_kv).view(B, T, nh, self.d_v)

        k_rope = self.w_kr(x).view(B, T, 1, self.d_rope)
        k_rope = apply_rope(k_rope, cos, sin).expand(B, T, nh, self.d_rope)
        k = torch.cat([k_nope, k_rope], dim=-1)           # (B,T,nh,d_nope+d_rope)

        # ---- attention ----
        q = q.transpose(1, 2)                             # (B,nh,T,D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # fused attention kernel (Flash / memory-efficient) instead of manual matmul.
        # is_causal handles the triangular mask; dropout only applies while training.
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).reshape(B, T, nh * self.d_v)
        return self.w_o(y)


class SwiGLU(nn.Module):
    """Gated feed-forward. Params ~= 3 * d * intermediate, matches a 4x GELU MLP."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, inter = cfg.n_embd, cfg.intermediate_size
        self.w1 = nn.Linear(d, inter, bias=False)   # gate
        self.w3 = nn.Linear(d, inter, bias=False)   # up
        self.w2 = nn.Linear(inter, d, bias=False)   # down
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class Block(nn.Module):
    """pre-norm residual block: x + Attn(Norm(x)); x + MLP(Norm(x))."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd, cfg.rms_norm_eps)
        self.attn = MLA(cfg)
        self.ln2 = RMSNorm(cfg.n_embd, cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.ln1(x), cos, sin)
        x = x + self.mlp(self.ln2(x))
        return x


class Cauliflower(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.n_embd, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.rope = RotaryEmbedding(cfg.qk_rope_head_dim, cfg.block_size, cfg.rope_base)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # residual output projections get a smaller std (GPT-2 style scaling)
        for name, p in self.named_parameters():
            if name.endswith("w_o.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool)),
            persistent=False,
        )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} > block_size {self.cfg.block_size}")

        cos, sin = self.rope(T)
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = blk(x, cos, sin)
        x = self.norm(x)
        logits = self.lm_head(x)                      # (B,T,vocab)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss

    def num_parameters(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, repetition_penalty=1.0, eos_token_id=None):
        self.eval()
        for _ in range(max_new_tokens):
            # penalise tokens already produced so the model stops looping
            if repetition_penalty and repetition_penalty != 1.0:
                pass
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if repetition_penalty and repetition_penalty != 1.0:
                for b in range(logits.size(0)):
                    seen = idx[b].tolist()
                    for t in set(seen):
                        if logits[b, t] > 0:
                            logits[b, t] = logits[b, t] / repetition_penalty
                        else:
                            logits[b, t] = logits[b, t] * repetition_penalty
            logits = logits / max(temperature, 1e-8)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=-1)
            # stop as soon as every sequence emitted the end-of-turn token
            if eos_token_id is not None and bool((idx_next == eos_token_id).all()):
                break
        return idx
