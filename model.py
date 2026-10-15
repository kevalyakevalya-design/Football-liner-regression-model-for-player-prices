print(" ouuu shiit")
"""Reusable GPT components extracted from MyServentDipV4.py.

Adapted book code: Copyright (c) Sebastian Raschka, Apache-2.0.
Source: https://github.com/rasbt/LLMs-from-scratch
Changes: extracted definitions, configuration/input validation, safe generation.
"""
import math
import torch
from torch import nn


def validate_config(cfg):
    required = {"vocab_size", "context_length", "emb_dim", "n_heads", "n_layers", "drop_rate", "qkv_bias"}
    if set(cfg) != required:
        raise ValueError(f"Config requires exactly: {sorted(required)}")
    for name in ("vocab_size", "context_length", "emb_dim", "n_heads", "n_layers"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if cfg["emb_dim"] % cfg["n_heads"]:
        raise ValueError("emb_dim must be divisible by n_heads")
    if not isinstance(cfg["drop_rate"], (int, float)) or not 0 <= cfg["drop_rate"] < 1:
        raise ValueError("drop_rate must be in [0, 1)")
    if type(cfg["qkv_bias"]) is not bool:
        raise ValueError("qkv_bias must be boolean")


class MultiHeadAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        if num_heads < 1 or d_out % num_heads:
            raise ValueError('d_out must be divisible by a positive num_heads')
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec


class LayerNorm(nn.Module):

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-05
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh((2.0 / torch.pi) ** 0.5 * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(cfg['emb_dim'], 4 * cfg['emb_dim']), GELU(), nn.Linear(4 * cfg['emb_dim'], cfg['emb_dim']))

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(d_in=cfg['emb_dim'], d_out=cfg['emb_dim'], context_length=cfg['context_length'], num_heads=cfg['n_heads'], dropout=cfg['drop_rate'], qkv_bias=cfg['qkv_bias'])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg['emb_dim'])
        self.norm2 = LayerNorm(cfg['emb_dim'])
        self.drop_shortcut = nn.Dropout(cfg['drop_rate'])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        validate_config(cfg)
        self.config = dict(cfg)
        self.tok_emb = nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])
        self.pos_emb = nn.Embedding(cfg['context_length'], cfg['emb_dim'])
        self.drop_emb = nn.Dropout(cfg['drop_rate'])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg['n_layers'])])
        self.final_norm = LayerNorm(cfg['emb_dim'])
        self.out_head = nn.Linear(cfg['emb_dim'], cfg['vocab_size'], bias=False)

    def forward(self, in_idx):
        if in_idx.ndim != 2 or in_idx.shape[0] == 0 or in_idx.shape[1] == 0:
            raise ValueError("Expected nonempty token IDs shaped (batch, sequence)")
        if in_idx.dtype != torch.long:
            raise ValueError("Token IDs must have torch.long dtype")
        if in_idx.shape[1] > self.config["context_length"]:
            raise ValueError("Sequence exceeds configured context length")
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    if idx.ndim != 2 or idx.shape[0] == 0 or idx.shape[1] == 0:
        raise ValueError('Provide a nonempty token sequence shaped (batch, tokens)')
    if (type(context_size) is not int or type(max_new_tokens) is not int
            or context_size <= 0 or max_new_tokens < 0
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError('Invalid generation length, context size or temperature')
    context_size = min(context_size, model.pos_emb.num_embeddings)
    vocab_size = model.out_head.out_features
    if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= vocab_size):
        raise ValueError(f'top_k must be between 1 and {vocab_size}')
    if eos_id is not None and (type(eos_id) is not int or not 0 <= eos_id < vocab_size):
        raise ValueError('eos_id is outside the vocabulary')
    was_training = model.training
    model.eval()
    finished = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(idx[:, -context_size:])[:, -1, :]
                if top_k is not None:
                    threshold = torch.topk(logits, top_k).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, float('-inf'))
                if temperature > 0:
                    # Center before scaling so very small temperatures cannot
                    # turn positive logits into inf, followed by inf - inf.
                    logits = logits - logits.max(dim=-1, keepdim=True).values
                    scale = max(float(temperature), torch.finfo(logits.dtype).tiny)
                    logits = logits / scale
                    idx_next = torch.multinomial(torch.softmax(logits, dim=-1), 1)
                else:
                    idx_next = torch.argmax(logits, dim=-1, keepdim=True)
                if eos_id is not None:
                    idx_next = torch.where(finished[:, None], eos_id, idx_next)
                    finished |= idx_next.squeeze(1).eq(eos_id)
                idx = torch.cat((idx, idx_next), dim=1)
                if eos_id is not None and finished.all().item():
                    break
    finally:
        model.train(was_training)
    return idx

"""Reusable GPT components extracted from MyServentDipV4.py.

Adapted book code: Copyright (c) Sebastian Raschka, Apache-2.0.
Source: https://github.com/rasbt/LLMs-from-scratch
Changes: extracted definitions, configuration/input validation, safe generation.
"""
import math
import torch
from torch import nn


def validate_config(cfg):
    required = {"vocab_size", "context_length", "emb_dim", "n_heads", "n_layers", "drop_rate", "qkv_bias"}
    if set(cfg) != required:
        raise ValueError(f"Config requires exactly: {sorted(required)}")
    for name in ("vocab_size", "context_length", "emb_dim", "n_heads", "n_layers"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if cfg["emb_dim"] % cfg["n_heads"]:
        raise ValueError("emb_dim must be divisible by n_heads")
    if (isinstance(cfg["drop_rate"], bool) or not isinstance(cfg["drop_rate"], (int, float))
            or not 0 <= cfg["drop_rate"] < 1):
        raise ValueError("drop_rate must be in [0, 1)")
    if type(cfg["qkv_bias"]) is not bool:
        raise ValueError("qkv_bias must be boolean")


class MultiHeadAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        if num_heads < 1 or d_out % num_heads:
            raise ValueError('d_out must be divisible by a positive num_heads')
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec


class LayerNorm(nn.Module):

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-05
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh((2.0 / torch.pi) ** 0.5 * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(cfg['emb_dim'], 4 * cfg['emb_dim']), GELU(), nn.Linear(4 * cfg['emb_dim'], cfg['emb_dim']))

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(d_in=cfg['emb_dim'], d_out=cfg['emb_dim'], context_length=cfg['context_length'], num_heads=cfg['n_heads'], dropout=cfg['drop_rate'], qkv_bias=cfg['qkv_bias'])
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg['emb_dim'])
        self.norm2 = LayerNorm(cfg['emb_dim'])
        self.drop_shortcut = nn.Dropout(cfg['drop_rate'])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        validate_config(cfg)
        self.config = dict(cfg)
        self.tok_emb = nn.Embedding(cfg['vocab_size'], cfg['emb_dim'])
        self.pos_emb = nn.Embedding(cfg['context_length'], cfg['emb_dim'])
        self.drop_emb = nn.Dropout(cfg['drop_rate'])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg['n_layers'])])
        self.final_norm = LayerNorm(cfg['emb_dim'])
        self.out_head = nn.Linear(cfg['emb_dim'], cfg['vocab_size'], bias=False)

    def forward(self, in_idx):
        if in_idx.ndim != 2 or in_idx.shape[0] == 0 or in_idx.shape[1] == 0:
            raise ValueError("Expected nonempty token IDs shaped (batch, sequence)")
        if in_idx.dtype != torch.long:
            raise ValueError("Token IDs must have torch.long dtype")
        if in_idx.shape[1] > self.config["context_length"]:
            raise ValueError("Sequence exceeds configured context length")
        if in_idx.min() < 0 or in_idx.max() >= self.config["vocab_size"]:
            raise ValueError("Token IDs must be in [0, vocab_size)")
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    if idx.ndim != 2 or idx.shape[0] == 0 or idx.shape[1] == 0:
        raise ValueError('Provide a nonempty token sequence shaped (batch, tokens)')
    if (type(context_size) is not int or type(max_new_tokens) is not int
            or context_size <= 0 or max_new_tokens < 0
            or not math.isfinite(temperature) or temperature < 0):
        raise ValueError('Invalid generation length, context size or temperature')
    context_size = min(context_size, model.pos_emb.num_embeddings)
    vocab_size = model.out_head.out_features
    if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= vocab_size):
        raise ValueError(f'top_k must be between 1 and {vocab_size}')
    if eos_id is not None and (type(eos_id) is not int or not 0 <= eos_id < vocab_size):
        raise ValueError('eos_id is outside the vocabulary')
    was_training = model.training
    model.eval()
    finished = torch.zeros(idx.shape[0], dtype=torch.bool, device=idx.device)
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = model(idx[:, -context_size:])[:, -1, :]
                if top_k is not None:
                    threshold = torch.topk(logits, top_k).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, float('-inf'))
                if temperature > 0:
                    # Center before scaling so very small temperatures cannot
                    # turn positive logits into inf, followed by inf - inf.
                    logits = logits - logits.max(dim=-1, keepdim=True).values
                    scale = max(float(temperature), torch.finfo(logits.dtype).tiny)
                    logits = logits / scale
                    idx_next = torch.multinomial(torch.softmax(logits, dim=-1), 1)
                else:
                    idx_next = torch.argmax(logits, dim=-1, keepdim=True)
                if eos_id is not None:
                    idx_next = torch.where(finished[:, None], torch.full_like(idx_next, eos_id), idx_next)
                    finished |= idx_next.squeeze(1).eq(eos_id)
                idx = torch.cat((idx, idx_next), dim=1)
                if eos_id is not None and finished.all().item():
                    break
    finally:
        model.train(was_training)
    return idx

