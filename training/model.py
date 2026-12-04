"""DATARA 10M: a compact decoder-only language model.

The architecture is deliberately small enough to experiment with locally.
It is a real trainable neural network, not a parameter-count label attached
to the retrieval engine. It requires a tokenizer with exactly VOCAB_SIZE IDs.
"""
import torch
from torch import nn
from torch.nn import functional as F

VOCAB_SIZE = 7828
D_MODEL = 256
N_HEADS = 8
N_LAYERS = 10
MAX_SEQ_LEN = 1024
FFN_DIM = 4 * D_MODEL
MODEL_NAME = "datara-10m"
MIN_PARAMETER_COUNT = 10_000_000


class CausalBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(D_MODEL)
        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL, bias=True)
        self.proj = nn.Linear(D_MODEL, D_MODEL, bias=True)
        self.norm2 = nn.LayerNorm(D_MODEL)
        self.fc1 = nn.Linear(D_MODEL, FFN_DIM, bias=True)
        self.fc2 = nn.Linear(FFN_DIM, D_MODEL, bias=True)

    def forward(self, x):
        batch, length, channels = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        head_dim = channels // N_HEADS

        def split_heads(tensor):
            return tensor.view(batch, length, N_HEADS, head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attended = attended.transpose(1, 2).contiguous().view(batch, length, channels)
        x = x + self.proj(attended)
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class DATARA10M(nn.Module):
    """A 10M-plus-parameter causal language model with tied token weights."""

    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.position_embedding = nn.Embedding(MAX_SEQ_LEN, D_MODEL)
        self.blocks = nn.ModuleList([CausalBlock() for _ in range(N_LAYERS)])
        self.final_norm = nn.LayerNorm(D_MODEL)
        # A small learned task calibration vector; applied to the first 64 logits.
        self.task_bias = nn.Parameter(torch.zeros(64))

    def forward(self, input_ids, targets=None):
        batch, length = input_ids.shape
        if length > MAX_SEQ_LEN:
            raise ValueError(f"Sequence length {length} exceeds {MAX_SEQ_LEN}")
        positions = torch.arange(length, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        # Weight tying avoids a second large vocabulary projection matrix.
        logits = F.linear(x, self.token_embedding.weight)
        logits = torch.cat(
            [logits[..., :64] + self.task_bias, logits[..., 64:]], dim=-1
        )
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1), ignore_index=-100
            )
        return logits, loss


def count_parameters(model=None):
    model = model or DATARA10M()
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


if __name__ == "__main__":
    model = DATARA10M()
    count = count_parameters(model)
    print(f"{MODEL_NAME}: {count:,} trainable parameters")
    if count < MIN_PARAMETER_COUNT:
        raise SystemExit(f"Parameter-count check failed: expected at least {MIN_PARAMETER_COUNT:,}, got {count:,}")

