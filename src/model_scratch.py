"""Scratch-initialized pre-norm Transformer for English-French translation."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len, dropout):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        scale = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * (-math.log(10000.0) / d_model)
        )
        encoding = torch.zeros(max_len, d_model)
        encoding[:, 0::2] = torch.sin(position * scale)
        encoding[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("encoding", encoding.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x + self.encoding[:, : x.size(1)])


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def _split_heads(self, x):
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q = self._split_heads(self.q_proj(query))
        k = self._split_heads(self.k_proj(key))
        v = self._split_heads(self.v_proj(value))
        # Boolean True means an attention position is allowed in PyTorch SDPA.
        context = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        context = context.transpose(1, 2).contiguous().view(
            query.size(0), query.size(1), self.d_model
        )
        return self.out_proj(context)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_ff)
        self.out_proj = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.out_proj(self.dropout(F.gelu(self.in_proj(x))))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        normalized = self.norm_attn(x)
        x = x + self.dropout(self.attn(normalized, normalized, normalized, src_mask))
        return x + self.dropout(self.ff(self.norm_ff(x)))


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout):
        super().__init__()
        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm_cross = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_out, src_mask, tgt_mask):
        normalized = self.norm_self(x)
        x = x + self.dropout(
            self.self_attn(normalized, normalized, normalized, tgt_mask)
        )
        x = x + self.dropout(
            self.cross_attn(self.norm_cross(x), enc_out, enc_out, src_mask)
        )
        return x + self.dropout(self.ff(self.norm_ff(x)))


class TransformerScratch(nn.Module):
    """Pre-norm, tied-target-embedding Transformer trained from random weights."""

    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=384,
        num_heads=8,
        num_encoder_layers=4,
        num_decoder_layers=4,
        d_ff=1536,
        max_len=192,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=0)
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        self.encoder_layers = nn.ModuleList(
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_encoder_layers)
        )
        self.decoder_layers = nn.ModuleList(
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_decoder_layers)
        )
        self.encoder_norm = nn.LayerNorm(d_model)
        self.decoder_norm = nn.LayerNorm(d_model)
        self.fc_out = nn.Linear(d_model, tgt_vocab_size, bias=False)
        self._init_parameters()
        # Tying target input/output embeddings improves scratch-data efficiency.
        self.fc_out.weight = self.tgt_embedding.weight

    def _init_parameters(self):
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)
        embedding_std = self.d_model ** -0.5
        nn.init.normal_(self.src_embedding.weight, mean=0.0, std=embedding_std)
        nn.init.normal_(self.tgt_embedding.weight, mean=0.0, std=embedding_std)
        with torch.no_grad():
            self.src_embedding.weight[0].zero_()
            self.tgt_embedding.weight[0].zero_()

    @staticmethod
    def make_src_mask(src):
        return (src != 0)[:, None, None, :]

    @staticmethod
    def make_tgt_mask(tgt):
        length = tgt.size(1)
        causal = torch.ones(length, length, dtype=torch.bool, device=tgt.device).tril()
        key_is_not_pad = (tgt != 0)[:, None, None, :]
        return key_is_not_pad & causal[None, None, :, :]

    def encode(self, src):
        src_mask = self.make_src_mask(src)
        x = self.pos_encoding(self.src_embedding(src) * math.sqrt(self.d_model))
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return self.encoder_norm(x), src_mask

    def decode(self, tgt, enc_out, src_mask):
        tgt_mask = self.make_tgt_mask(tgt)
        x = self.pos_encoding(self.tgt_embedding(tgt) * math.sqrt(self.d_model))
        for layer in self.decoder_layers:
            x = layer(x, enc_out, src_mask, tgt_mask)
        return self.fc_out(self.decoder_norm(x))

    def forward(self, src, tgt):
        enc_out, src_mask = self.encode(src)
        return self.decode(tgt[:, :-1], enc_out, src_mask)

    @torch.no_grad()
    def greedy_decode(self, src, start_symbol, end_symbol, max_len=None):
        self.eval()
        max_len = max_len or self.max_len
        enc_out, src_mask = self.encode(src)
        tgt = torch.full(
            (src.size(0), 1), start_symbol, dtype=torch.long, device=src.device
        )
        finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        eos = torch.full((src.size(0), 1), end_symbol, dtype=torch.long, device=src.device)
        for _ in range(max_len - 1):
            next_token = self.decode(tgt, enc_out, src_mask)[:, -1].argmax(-1, keepdim=True)
            next_token = torch.where(finished[:, None], eos, next_token)
            tgt = torch.cat((tgt, next_token), dim=1)
            finished |= next_token[:, 0] == end_symbol
            if finished.all():
                break
        return tgt

    @torch.no_grad()
    def beam_decode(self, src, start_symbol, end_symbol, beam_width=4,
                    max_len=None, length_penalty=0.7):
        """Beam search for a single source sequence; returns token ids."""
        self.eval()
        max_len = max_len or self.max_len
        enc_out, src_mask = self.encode(src)
        # Beams are (token_ids, cumulative_logprob); all active beams share a length.
        beams = [([start_symbol], 0.0)]
        completed = []

        for _ in range(max_len - 1):
            if not beams:
                break
            n = len(beams)
            seqs = torch.tensor(
                [tokens for tokens, _ in beams], dtype=torch.long, device=src.device
            )
            enc = enc_out.expand(n, -1, -1)
            mask = src_mask.expand(n, -1, -1, -1)
            logits = self.decode(seqs, enc, mask)[:, -1].float()
            logp = F.log_softmax(logits, dim=-1)

            candidates = []
            for i, (tokens, score) in enumerate(beams):
                topk = logp[i].topk(beam_width)
                for prob, idx in zip(topk.values.tolist(), topk.indices.tolist()):
                    new_tokens = tokens + [idx]
                    new_score = score + prob
                    if idx == end_symbol:
                        completed.append((new_tokens, new_score))
                    else:
                        candidates.append((new_tokens, new_score))

            candidates.sort(key=lambda item: item[1], reverse=True)
            beams = candidates[:beam_width]

        # Remaining active beams are truncated hypotheses.
        for tokens, score in beams:
            completed.append((tokens + [end_symbol], score))
        if not completed:
            return torch.tensor([[start_symbol, end_symbol]], device=src.device)

        def normalized(item):
            tokens, score = item
            # GNMT-style length normalization: ((5 + len) / 6) ** alpha
            return score / (((5 + len(tokens)) / 6) ** length_penalty)

        best_tokens = max(completed, key=normalized)[0]
        return torch.tensor([best_tokens], device=src.device)
