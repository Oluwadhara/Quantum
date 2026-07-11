from crypto.key_manager import KeyManager
from crypto.aes_encrypt import AESEncryptor
from crypto.encrypted_package import EncryptedPackage


# ---------------------------------------------------
# Generate receiver's ML-KEM keys
# ---------------------------------------------------

public_key, secret_key = KeyManager.generate_mlkem_keypair()

# ---------------------------------------------------
# Sender performs encapsulation
# ---------------------------------------------------

kem_ciphertext, sender_secret = KeyManager.encapsulate(public_key)

# ---------------------------------------------------
# Encrypt
# ---------------------------------------------------

message = "Hello Quantum Safe Steganography!"

package = AESEncryptor.encrypt(
    message,
    sender_secret
)

# Attach ML-KEM ciphertext
package.kem_ciphertext = kem_ciphertext

print("\nEncryption Successful!\n")

print(package)

print()

print("KEM Ciphertext Length:", len(package.kem_ciphertext))
print("Nonce Length:", len(package.nonce))
print("Tag Length:", len(package.tag))
print("Ciphertext Length:", len(package.ciphertext))

print()

print("Serialized Size:", package.size(), "bytes")

# ---------------------------------------------------
# Serialize
# ---------------------------------------------------

blob = package.to_bytes()

print("Serialized Blob Length:", len(blob))

# ---------------------------------------------------
# Deserialize
# ---------------------------------------------------

recovered = EncryptedPackage.from_bytes(blob)

print("\nRecovered Package\n")

print(recovered)

print()

print("Packages Match:")

print(package.kem_ciphertext == recovered.kem_ciphertext)
print(package.nonce == recovered.nonce)
print(package.tag == recovered.tag)
print(package.ciphertext == recovered.ciphertext)