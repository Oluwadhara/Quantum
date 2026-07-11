import torch

from models.attention import (
    ChannelAttention,
    SpatialAttention,
    CBAM
)

print("=" * 60)

x = torch.randn(

    4,

    64,

    128,

    128

)

print("Input:", x.shape)

channel = ChannelAttention(64)

y = channel(x)

print("Channel Attention:", y.shape)

spatial = SpatialAttention()

y = spatial(y)

print("Spatial Attention:", y.shape)

cbam = CBAM(64)

y = cbam(x)

print("CBAM:", y.shape)

print("=" * 60)