"""
Modern Causal Transformer for Model A
Implements GQA, RoPE, RMSNorm, SwiGLU with strict causal attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    Normalizes each token vector by its root-mean-square scale.
    """

    def __init__(self, d_model: int, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.gain = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        scale = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return self.gain * x / scale


class RotaryEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).
    Rotates paired coordinates of query and key vectors by position-dependent angles.
    """

    def __init__(self, d_model: int, max_seq_len: int = 4096, base: int = 10000):
        super().__init__()
        self.d_model = d_model
        self.base = base

        # Create frequency matrix
        freqs = 1.0 / (base ** (torch.arange(0, d_model, 2).float() / d_model))
        t = torch.arange(max_seq_len)
        freqs = torch.outer(t, freqs)  # (max_seq_len, d_model/2)

        # Compute sin and cos
        self.register_buffer('freqs', freqs)
        self.register_buffer('cos', torch.cos(freqs))
        self.register_buffer('sin', torch.sin(freqs))

    def forward(self, x: torch.Tensor, seq_len: int) -> tuple:
        """
        Apply rotary embeddings to input.

        Args:
            x: Input tensor (batch, seq_len, d_model)
            seq_len: Current sequence length

        Returns:
            Tuple of (cos, sin) for rotation
        """
        cos = self.cos[:seq_len]
        sin = self.sin[:seq_len]
        return cos, sin

    @staticmethod
    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        """
        Rotate input tensor by 180 degrees (swap first and second half).
        """
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack([-x2, x1], dim=-1).reshape(x.shape)

    def apply_rotary(self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple:
        """
        Apply rotary embeddings to query and key.

        Args:
            q: Query tensor (batch, n_heads, seq_len, d_head)
            k: Key tensor (batch, n_heads, seq_len, d_head)
            cos: Cosine embeddings (seq_len, d_head/2)
            sin: Sine embeddings (seq_len, d_head/2)

        Returns:
            Rotated (q, k)
        """
        # Split q and k into two halves
        q1, q2 = q[..., ::2], q[..., 1::2]
        k1, k2 = k[..., ::2], k[..., 1::2]

        # Reshape cos/sin for broadcasting
        # cos, sin: (seq_len, d_head/2) -> (1, 1, seq_len, d_head/2)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        # Apply rotation
        q1_rot = q1 * cos - q2 * sin
        q2_rot = q1 * sin + q2 * cos
        k1_rot = k1 * cos - k2 * sin
        k2_rot = k1 * sin + k2 * cos

        # Concatenate back
        q_embed = torch.stack([q1_rot, q2_rot], dim=-1).reshape(q.shape)
        k_embed = torch.stack([k1_rot, k2_rot], dim=-1).reshape(k.shape)

        return q_embed, k_embed


class GroupedQueryAttention(nn.Module):
    """
    Grouped Query Attention (GQA).
    Each key/value head serves a group of query heads.
    """

    def __init__(
        self,
        d_model: int,
        n_query_heads: int,
        n_kv_heads: int,
        max_seq_len: int = 4096,
        rope_base: int = 10000,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_query_heads = n_query_heads
        self.n_kv_heads = n_kv_heads
        self.d_head = d_model // n_query_heads
        self.dropout = dropout

        assert n_query_heads % n_kv_heads == 0, "n_query_heads must be divisible by n_kv_heads"
        self.repeats = n_query_heads // n_kv_heads

        # Projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # Rotary embeddings
        self.rope = RotaryEmbedding(self.d_head, max_seq_len, rope_base)

        # Causal mask
        self.register_buffer(
            'causal_mask',
            torch.triu(torch.ones(max_seq_len, max_seq_len) * float('-inf'), diagonal=1)
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass with grouped query attention.

        Args:
            x: Input tensor (batch, seq_len, d_model)
            mask: Optional attention mask (batch, seq_len, seq_len)

        Returns:
            Output tensor (batch, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape

        # Project to Q, K, V
        Q = self.q_proj(x)  # (batch, seq_len, d_model)
        K = self.k_proj(x)  # (batch, seq_len, n_kv_heads * d_head)
        V = self.v_proj(x)  # (batch, seq_len, n_kv_heads * d_head)

        # Reshape for multi-head
        Q = Q.view(batch_size, seq_len, self.n_query_heads, self.d_head).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        # Q: (batch, n_query_heads, seq_len, d_head)
        # K, V: (batch, n_kv_heads, seq_len, d_head)

        # Repeat K, V for grouped attention
        K = K.repeat_interleave(self.repeats, dim=1)  # (batch, n_query_heads, seq_len, d_head)
        V = V.repeat_interleave(self.repeats, dim=1)  # (batch, n_query_heads, seq_len, d_head)

        # Apply rotary embeddings
        cos, sin = self.rope(x, seq_len)
        Q, K = self.rope.apply_rotary(Q, K, cos, sin)

        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)
        # scores: (batch, n_query_heads, seq_len, seq_len)

        # Apply causal mask
        causal = self.causal_mask[:seq_len, :seq_len]
        scores = scores + causal

        # Apply optional mask
        if mask is not None:
            scores = scores + mask

        # Softmax
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)

        # Apply attention to values
        output = torch.matmul(attn_weights, V)
        # output: (batch, n_query_heads, seq_len, d_head)

        # Merge heads
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch_size, seq_len, self.d_model)

        # Output projection
        output = self.o_proj(output)

        return output


class SwiGLU(nn.Module):
    """
    SwiGLU activation function.
    Gated feed-forward layer with SiLU gate.
    """

    def __init__(self, d_model: int, d_ff: int, bias: bool = False):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.value_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.out_proj = nn.Linear(d_ff, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, d_model)

        Returns:
            Output tensor (batch, seq_len, d_model)
        """
        gate = F.silu(self.gate_proj(x))
        value = self.value_proj(x)
        return self.out_proj(gate * value)


class TransformerBlock(nn.Module):
    """
    Pre-normalized Transformer decoder block.
    Architecture: RMSNorm -> GQA -> Residual -> RMSNorm -> SwiGLU -> Residual
    """

    def __init__(
        self,
        d_model: int,
        n_query_heads: int,
        n_kv_heads: int,
        d_ff: int,
        max_seq_len: int = 4096,
        rope_base: int = 10000,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.attention = GroupedQueryAttention(
            d_model=d_model,
            n_query_heads=n_query_heads,
            n_kv_heads=n_kv_heads,
            max_seq_len=max_seq_len,
            rope_base=rope_base,
            dropout=dropout,
        )
        self.feed_forward = SwiGLU(d_model=d_model, d_ff=d_ff)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: Input tensor (batch, seq_len, d_model)
            mask: Optional attention mask

        Returns:
            Output tensor (batch, seq_len, d_model)
        """
        # Pre-norm attention with residual
        h = self.norm1(x)
        h = self.attention(h, mask)
        x = x + self.dropout(h)

        # Pre-norm feed-forward with residual
        h = self.norm2(x)
        h = self.feed_forward(h)
        x = x + self.dropout(h)

        return x


class MarketStateTransformer(nn.Module):
    """
    Modern Causal Transformer for Model A market-state forecasting.
    Implements the architecture from Section 08 of the blueprint.
    """

    def __init__(
        self,
        n_features: int = 31,
        d_model: int = 256,
        n_layers: int = 6,
        n_query_heads: int = 8,
        n_kv_heads: int = 4,
        d_ff: int = 1024,
        max_seq_len: int = 512,
        rope_base: int = 10000,
        dropout: float = 0.1,
        n_horizons: int = 3,
        n_quantiles: int = 5,
    ):
        """
        Args:
            n_features: Number of input features (31 for Model A)
            d_model: Model dimension
            n_layers: Number of transformer blocks
            n_query_heads: Number of query attention heads
            n_kv_heads: Number of key/value attention heads
            d_ff: Feed-forward dimension
            max_seq_len: Maximum sequence length
            rope_base: RoPE base frequency
            dropout: Dropout rate
            n_horizons: Number of prediction horizons
            n_quantiles: Number of return-distribution quantiles per horizon
        """
        super().__init__()

        self.n_features = n_features
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_query_heads = n_query_heads
        self.n_kv_heads = n_kv_heads
        self.n_horizons = n_horizons
        self.n_quantiles = n_quantiles

        # Input projection
        self.input_proj = nn.Linear(n_features, d_model)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=d_model,
                n_query_heads=n_query_heads,
                n_kv_heads=n_kv_heads,
                d_ff=d_ff,
                max_seq_len=max_seq_len,
                rope_base=rope_base,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

        # Final normalization
        self.norm = RMSNorm(d_model)

        # Prediction heads
        self.return_head = nn.Linear(d_model, n_horizons)  # Expected return
        self.direction_head = nn.Linear(d_model, n_horizons * 3)  # Direction (3 classes)
        self.volatility_head = nn.Linear(d_model, n_horizons)  # Volatility
        # Return-distribution head: n_quantiles quantile estimates per
        # horizon (blueprint section 15 "Distribution" target).
        self.quantile_head = nn.Linear(d_model, n_horizons * n_quantiles)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using Xavier/Glorot uniform."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass.

        Args:
            x: Input tensor (batch, seq_len, n_features)
            mask: Optional attention mask (batch, seq_len, seq_len)

        Returns:
            Dictionary with predictions:
            - return_pred: (batch, n_horizons)
            - direction_logits: (batch, n_horizons, 3)
            - volatility_pred: (batch, n_horizons)
        """
        # Input projection
        x = self.input_proj(x)  # (batch, seq_len, d_model)

        # Transformer blocks
        for block in self.blocks:
            x = block(x, mask)

        # Final normalization
        x = self.norm(x)

        # Use last token for prediction (causal: can only see past)
        last_token = x[:, -1, :]  # (batch, d_model)

        # Predictions
        return_pred = self.return_head(last_token)  # (batch, n_horizons)
        direction_logits = self.direction_head(last_token).view(-1, self.n_horizons, 3)  # (batch, n_horizons, 3)
        volatility_pred = self.volatility_head(last_token)  # (batch, n_horizons)
        quantile_pred = self.quantile_head(last_token).view(
            -1, self.n_horizons, self.n_quantiles
        )  # (batch, n_horizons, n_quantiles)
        # Keep quantile estimates monotone (isotonic safeguard).
        quantile_pred, _ = torch.sort(quantile_pred, dim=-1)

        return {
            'return_pred': return_pred,
            'direction_logits': direction_logits,
            'volatility_pred': volatility_pred,
            'quantile_pred': quantile_pred,
        }

    def get_num_params(self) -> int:
        """Return total number of parameters."""
        return sum(p.numel() for p in self.parameters())

    def get_num_trainable_params(self) -> int:
        """Return number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Test the model
    print("Testing Modern Causal Transformer")

    # Small model (smoke test)
    model = MarketStateTransformer(
        n_features=31,
        d_model=128,
        n_layers=4,
        n_query_heads=4,
        n_kv_heads=2,
        d_ff=512,
        max_seq_len=256,
        n_horizons=3,
    )

    print(f"Model parameters: {model.get_num_params():,}")
    print(f"Trainable parameters: {model.get_num_trainable_params():,}")

    # Test forward pass
    batch_size = 4
    seq_len = 128
    x = torch.randn(batch_size, seq_len, 31)

    outputs = model(x)
    print(f"\nOutput shapes:")
    print(f"  return_pred: {outputs['return_pred'].shape}")
    print(f"  direction_logits: {outputs['direction_logits'].shape}")
    print(f"  volatility_pred: {outputs['volatility_pred'].shape}")

    # Test with different sequence lengths
    x2 = torch.randn(2, 200, 31)
    outputs2 = model(x2)
    print(f"\nVariable seq_len test:")
    print(f"  return_pred: {outputs2['return_pred'].shape}")

    print("\nTransformer test passed!")
