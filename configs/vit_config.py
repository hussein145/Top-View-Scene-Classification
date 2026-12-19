from dataclasses import dataclass


@dataclass
class ViTConfig:

    # Patch Embedding
    patch_size: int = 16
    embed_dim: int = 384

    # Transformer Encoder
    transformer_blocks: int = 6
    attention_heads: int = 6

    # MLP
    mlp_ratio: int = 4

    # Regularization
    dropout: float = 0.1