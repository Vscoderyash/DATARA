"""Compact bidirectional span readers built from the DATARA transformer blocks."""
import torch
from torch import nn
from torch.nn import functional as F

from training.small_models import DATARACompact


class DATARASpanReader(DATARACompact):
    def __init__(self, config):
        super().__init__(config)
        del self.task_bias
        self.qa_head = nn.Linear(config.d_model, 2)

    def forward(self, input_ids, attention_mask=None):
        batch, length = input_ids.shape
        positions = torch.arange(length, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
        mask = attention_mask[:, None, None, :] if attention_mask is not None else None
        for block in self.blocks:
            q, k, v = block.qkv(block.norm1(x)).chunk(3, dim=-1)
            heads = self.config.n_heads
            width = self.config.d_model // heads
            def split(tensor):
                return tensor.view(batch, length, heads, width).transpose(1, 2)
            attended = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
            attended = attended.transpose(1, 2).contiguous().view(batch, length, self.config.d_model)
            x = x + block.proj(attended)
            x = x + block.fc2(F.gelu(block.fc1(block.norm2(x))))
        return self.qa_head(self.final_norm(x)).unbind(dim=-1)
