from crypto.key_manager import KeyManager
from crypto.pqc_service import PQCService
from crypto.encrypted_package import EncryptedPackage

from utils.bit_utils import BitUtils

# ----------------------------------------------------
# Generate keys
# ----------------------------------------------------

public_key, secret_key = KeyManager.generate_mlkem_keypair()

# ----------------------------------------------------
# Encrypt
# ----------------------------------------------------

package = PQCService.encrypt(
    "Hello Quantum!",
    public_key
)

# ----------------------------------------------------
# Serialize
# ----------------------------------------------------

package_bytes = package.to_bytes()

print("Package Bytes:", len(package_bytes))

# ----------------------------------------------------
# Bytes -> Bits
# ----------------------------------------------------

bits = BitUtils.bytes_to_bits(package_bytes)

print("Bit Length:", len(bits))

# ----------------------------------------------------
# Bits -> Bytes
# ----------------------------------------------------

recovered_bytes = BitUtils.bits_to_bytes(bits)

print("Bytes Match:",
      recovered_bytes == package_bytes)

# ----------------------------------------------------
# Bytes -> Tensor
# ----------------------------------------------------

tensor = BitUtils.bytes_to_tensor(package_bytes)

print("Tensor Shape:",
      tensor.shape)

# ----------------------------------------------------
# Tensor -> Bytes
# ----------------------------------------------------

restored = BitUtils.tensor_to_bytes(
    tensor
)

print("Tensor Conversion Match:",
      restored == package_bytes)

# ----------------------------------------------------
# Deserialize
# ----------------------------------------------------

recovered_package = EncryptedPackage.from_bytes(
    restored
)

print("Package Recovery:",
      recovered_package.ciphertext ==
      package.ciphertext)

# ----------------------------------------------------
# Decrypt
# ----------------------------------------------------

message = PQCService.decrypt(
    recovered_package,
    secret_key
)

print()

print("Recovered Message:")

print(message)