from models.dataset import QuantumStegoDataset

dataset = QuantumStegoDataset(

    image_folder="data/cover_images",

    message_file="data/secret_messages/messages.txt"

)

print()

print("Dataset Size:", len(dataset))

sample = dataset[0]

print()

print("Filename:", sample["filename"])

print()

print("Message:")

print(sample["message"])

print()

print("Image Shape:")

print(sample["image"].shape)

print()

print("Payload Shape:")

print(sample["payload"].shape)

print()

print("Payload Length:")

print(sample["payload"].numel())