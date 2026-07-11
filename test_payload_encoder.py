import torch

from models.payload_encoder import PayloadEncoder

from crypto.payload_formatter import PayloadFormatter

payload_bits = (
    PayloadFormatter.payload_capacity_bits()
)

model = PayloadEncoder()

payload = torch.randint(
    0,
    2,
    (4, payload_bits)
).float()

output = model(payload)

print("=" * 60)

print("Input Payload:")
print(payload.shape)

print()

print("Output Feature Map:")
print(output.shape)

print()

print("Feature Channels:", output.shape[1])

print("Spatial Size:", output.shape[2:])

print("=" * 60)