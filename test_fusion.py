import torch

from models.fusion import (
    PayloadPyramid,
    ProgressiveFusion
)

payload = torch.randn(
    2,
    64,
    64,
    64
)

image = torch.randn(
    2,
    64,
    64,
    64
)

pyramid = PayloadPyramid()

payload_levels = pyramid(payload)

print(payload_levels[0].shape)
print(payload_levels[1].shape)
print(payload_levels[2].shape)

fusion = ProgressiveFusion()

x = fusion(
    image,
    payload_levels,
    stage=1
)

print(x.shape)

x = fusion(
    image,
    payload_levels,
    stage=2
)

print(x.shape)

x = fusion(
    image,
    payload_levels,
    stage=3
)

print(x.shape)