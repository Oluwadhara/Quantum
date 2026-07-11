import torch

from models.encoder import ImageEncoder

model = ImageEncoder()

image = torch.randn(

    2,

    3,

    256,

    256

)

features = model(image)

print("=" * 60)

for name, stage in features.items():

    print(name)

    print("Residual :", stage.residual.shape)

    print("Channel  :", stage.channel.shape)

    print("Attention:", stage.spatial_map.shape)

    print("Output   :", stage.output.shape)

    print()

print("=" * 60)