import torch

from models.blocks import (
    ConvBlock,
    DoubleConv,
    ResidualBlock,
    DownsampleBlock,
    UpsampleBlock,
    ResidualStack,
    OutputBlock
)

x = torch.randn(2, 3, 256, 256)

print("=" * 60)

print("Input:", x.shape)

conv = ConvBlock(3, 64)

x1 = conv(x)

print("ConvBlock:", x1.shape)

double = DoubleConv(64, 64)

x2 = double(x1)

print("DoubleConv:", x2.shape)

res = ResidualBlock(64)

x3 = res(x2)

print("Residual:", x3.shape)

down = DownsampleBlock(64, 128)

x4 = down(x3)

res = ResidualBlock(
    64,
    use_se=True
)

x3 = res(x2)

print("Residual + SE:", x3.shape)

stack = ResidualStack(
    128,
    num_blocks=4,
    use_se=True
)

x5 = stack(x4)

print("ResidualStack + SE:", x5.shape)

print("Downsample:", x4.shape)

stack = ResidualStack(128)

x5 = stack(x4)

print("ResidualStack:", x5.shape)

up = UpsampleBlock(128, 64)

x6 = up(x5)

print("Upsample:", x6.shape)

out = OutputBlock(64)

x7 = out(x6)

print("Output:", x7.shape)

print("=" * 60)