import torch
from torch import nn as nn
from typing import Optional, Type
from timm.layers._fx import register_notrace_function
from timm.models.vision_transformer import Attention, Mlp

@torch.fx.wrap
@register_notrace_function
def maybe_add_mask(scores: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
    return scores if attn_mask is None else scores + attn_mask


class SparseAttention(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            scale_norm: bool = False,
            proj_bias: bool = True,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: Optional[Type[nn.Module]] = None,
            device=None,
            dtype=None
    ) -> None:
        super().__init__()
        dd = {'device': device, 'dtype': dtype}
        assert dim % num_heads == 0
        if qk_norm or scale_norm:
            assert norm_layer is not None
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias, **dd)
        self.k_proj = nn.Linear(dim, dim, bias=qkv_bias, **dd)
        self.v_proj = nn.Linear(dim, dim, bias=qkv_bias, **dd)
        self.q_norm = norm_layer(self.head_dim, **dd) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim, **dd) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.norm = norm_layer(dim, **dd) if scale_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim, bias=proj_bias, **dd)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
            self,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            attn_mask=False,
    ) -> torch.Tensor:
        B, _, C = q.shape
        q = self.q_proj(q).reshape(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.k_proj(k).reshape(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.v_proj(v).reshape(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        q, k = self.q_norm(q), self.k_norm(k)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1) # (B, H, N1, N2)

        if attn_mask:
            attn_score = attn.softmax(dim=-1) # (B, H, N1, N2)

            attn_score = attn_score.mean(dim=1) # (B, N1, N2)

            k = min(64, attn_score.size(-1))

            even_score = attn_score[:, 0::2, :].mean(dim=1) # (B, N2)

            odd_score = attn_score[:, 1::2, :].mean(dim=1) # (B, N2)

            _, even_topk_idx = torch.topk(even_score, k=k, dim=-1) # (B, K)
            _, odd_topk_idx = torch.topk(odd_score, k=k, dim=-1) # (B, K)

            even_mask = attn.new_full(even_score.shape, float("-inf")) # (B, N2)
            odd_mask = attn.new_full(odd_score.shape, float("-inf")) # (B, N2)

            even_mask.scatter_(-1, even_topk_idx, 0.0)
            odd_mask.scatter_(-1, odd_topk_idx, 0.0)

            attn_mask = attn.new_full(attn_score.shape, float("-inf")) # (B, N1, N2)

            attn_mask[:, 0::2, :] = even_mask[:, None, :]
            attn_mask[:, 1::2, :] = odd_mask[:, None, :]

            attn_mask = attn_mask[:, None, :, :] # (B, 1, N1, N2)

            attn = maybe_add_mask(attn, attn_mask)

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v

        x = x.transpose(1, 2).reshape(B, -1, C)
        x = self.norm(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()  
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp1 = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.sparse_attn = SparseAttention(hidden_size, num_heads=num_heads, qkv_bias=True)

        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.self_attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True)

        self.norm4 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp2 = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

        self.v_norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 9 * hidden_size, bias=True)
        )

        def build_step_causal_mask(T):
            L = 2 * T
            idx = torch.arange(L)
            step = idx // 2
            allow = step[:, None] >= step[None, :] # [L, L]

            mask = torch.zeros(L, L)
            mask = mask.masked_fill(~allow, float("-inf"))
            return mask
        tgt_mask = build_step_causal_mask(T=16)
        self.register_buffer("tgt_mask", tgt_mask)

    def modulate(self, x, shift, scale):
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x, v, c):
        shift_mlp1, scale_mlp1, gate_mlp1, shift_msa, scale_msa, gate_msa, shift_mlp2, scale_mlp2, gate_mlp2 = self.adaLN_modulation(c).chunk(9, dim=1)
        x = x + gate_mlp1.unsqueeze(1) * self.mlp1(self.modulate(self.norm1(x), shift_mlp1, scale_mlp1))
        x = x + self.sparse_attn(self.norm2(x), self.v_norm(v), v, attn_mask=True)
        x = x + gate_msa.unsqueeze(1) * self.self_attn(self.modulate(self.norm3(x), shift_msa, scale_msa), self.tgt_mask)
        x = x + gate_mlp2.unsqueeze(1) * self.mlp2(self.modulate(self.norm4(x), shift_mlp2, scale_mlp2))
        return x
