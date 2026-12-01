import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        Q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.w_o(context)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))


class GPTDecoderLayer(nn.Module):
    """Decoder-only layer (no cross-attention)"""
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.masked_self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention with causal masking
        attn_out = self.masked_self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_out))
        # Feed forward
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))
        return x


class GPTModel(nn.Module):
    """Decoder-only Transformer (GPT-style)"""
    def __init__(
        self,
        vocab_size,
        d_model=384,
        num_heads=8,
        num_layers=8,
        d_ff=1536,
        max_len=256,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.layers = nn.ModuleList(
            [GPTDecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)]
        )
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)
        self._init_parameters()

    def nucleus_sampling(self, logits, p=0.9):
        """Filter logits using nucleus (top-p) sampling"""
        # Sort and get cumulative probabilities
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        # Remove tokens with cumulative probability > p
        sorted_indices_to_remove = cumulative_probs > p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_logits[sorted_indices_to_remove] = -float('inf')
        # Sort back to original order and return
        _, reverse_indices = torch.sort(sorted_indices, descending=False)
        final_logits = sorted_logits.gather(1, reverse_indices)
        return final_logits

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_causal_mask(self, tgt):
        """Create causal mask for autoregressive generation"""
        seq_len = tgt.size(1)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=tgt.device)).bool()
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(1)  # [1, 1, seq_len, seq_len]
        return causal_mask

    def forward(self, x):
        """
        Forward pass for language modeling
        x: [batch_size, seq_len] - input token IDs
        Returns: [batch_size, seq_len, vocab_size] - logits for next token
        """
        # Embedding + positional encoding
        x = self.embedding(x) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        
        # Causal mask
        mask = self.make_causal_mask(x)
        
        # Pass through decoder layers
        for layer in self.layers:
            x = layer(x, mask)
        
        # Output projection
        logits = self.fc_out(x)
        return logits

    @torch.no_grad()
    def generate(self, prompt, tokenizer, max_new_tokens=50, temperature=1.0, top_k=None, top_p=None):
        """
        Generate text autoregressively
        prompt: str - input text
        tokenizer: trained tokenizer
        max_new_tokens: int - maximum tokens to generate
        temperature: float - sampling temperature
        top_k: int - top-k sampling (None for greedy)
        top_p: float - nucleus sampling (None for greedy)
        """
        self.eval()
        
        # Encode prompt
        encoded = tokenizer.encode(prompt)
        input_ids = encoded.ids
        
        # Truncate if too long
        if len(input_ids) > self.max_len:
            input_ids = input_ids[-self.max_len:]
        
        # Convert to tensor
        input_ids = torch.tensor([input_ids], dtype=torch.long, device=self.embedding.weight.device)
        
        # Generate
        for _ in range(max_new_tokens):
            # Get logits
            logits = self.forward(input_ids)
            
            # Get next token logits (last position)
            next_token_logits = logits[:, -1, :] / temperature
            
            # Apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                next_token_logits[next_token_logits < v[:, [-1]]] = -float('inf')

            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to input
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Stop if we hit max length
            if input_ids.size(1) >= self.max_len:
                break
        
        # Decode generated text
        generated_ids = input_ids[0].tolist()
        generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        return generated_text
