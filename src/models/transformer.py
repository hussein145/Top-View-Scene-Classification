import torch
import torchvision
import torch.nn as nn

from configs.vit_config import ViTConfig
from src.preprocess import DataConfig, CLASS_NAMES

class PatchEmbedding(nn.Module):
    def __init__(self,
                vit_config: ViTConfig,
                data_config: DataConfig):
        super().__init__()
        
        self.image_size = data_config.image_size
        self.in_channels = 3 
        self.patch_size = vit_config.patch_size
        self.embed_dim = vit_config.embed_dim
        
        # Calculate number of patches
        assert self.image_size % self.patch_size == 0, (
            "Image size must be divisible by patch size"
        )

        self.num_patches = (
            self.image_size // self.patch_size
        ) ** 2

        
        self.patch_embed=nn.Conv2d(
            in_channels=self.in_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size
        )
        
    def forward(self, x):
        
        x = self.patch_embed(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)

        return x
    

class TransformerEncoder(nn.Module):
    def __init__(self, vit_config: ViTConfig):
        super().__init__()
        
        self.embed_dim = vit_config.embed_dim
        self.num_heads = vit_config.attention_heads
        self.mlp_ratio = vit_config.mlp_ratio
        self.dropout = vit_config.dropout
        
        self.multi_head_attention= nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            batch_first=True
        )
        
        self.norm1 = nn.LayerNorm(self.embed_dim)
        self.norm2 = nn.LayerNorm(self.embed_dim)
        
        self.mlp = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim * self.mlp_ratio),
            nn.GELU(),
            nn.Linear(self.embed_dim * self.mlp_ratio, self.embed_dim)
        )
        
    def forward(self, x):
        residual1 = x
        # Multi-head Self-Attention
        x = self.norm1(x)
        attn_output = self.multi_head_attention(x, x, x)[0]
        x = residual1 + attn_output
        residual2 = x
        
        # MLP
        x = self.norm2(x)
        mlp_output = self.mlp(x)
        x = residual2 + mlp_output
        
        return x
    
class MLPHead(nn.Module):
    def __init__(self, vit_config: ViTConfig, num_classes: int):
        super().__init__()
        
        self.embed_dim = vit_config.embed_dim
        self.num_classes = num_classes
        
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.num_classes)
        )
        
    def forward(self, x):
        x=self.mlp_head(x)
        return x
    
    
class VisionTransformer(nn.Module):
    def __init__(self, vit_config: ViTConfig, data_config: DataConfig):
        super().__init__()
        
        self.patch_embedding = PatchEmbedding(vit_config, data_config)
        self.cls_token=nn.Parameter(torch.randn(1, 1, vit_config.embed_dim))
        self.position_embedding = nn.Parameter(torch.randn(1, self.patch_embedding.num_patches + 1, vit_config.embed_dim))
        self.transformer_blocks = nn.Sequential(
            *[TransformerEncoder(vit_config) for _ in range(vit_config.transformer_blocks)]
        )
        self.mlp_head = MLPHead(vit_config, num_classes=len(CLASS_NAMES))
        
    def forward(self, x):
        x = self.patch_embedding(x)
        B=x.shape[0]
        cls_tokens=self.cls_token.expand(B, -1, -1)
        x=torch.cat((cls_tokens, x), dim=1)
        x=x + self.position_embedding
        x = self.transformer_blocks(x)
        x=x[:, 0]  # Use the class token
        
            
        x = self.mlp_head(x)
        
        return x