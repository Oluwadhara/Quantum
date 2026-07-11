from crypto.key_manager import KeyManager
from crypto.pqc_service import PQCService
from crypto.payload_formatter import PayloadFormatter

from utils.config import PAYLOAD_SIZE

# --------------------------------------------
# Generate receiver keys
# --------------------------------------------

public_key, secret_key = KeyManager.generate_mlkem_keypair()

message = (
    "Hello from the Payload Formatter!"
)

# --------------------------------------------
# Encrypt
# --------------------------------------------

package = PQCService.encrypt(
    message,
    public_key
)

print("\nOriginal Package")

print(package)

# --------------------------------------------
# Format
# --------------------------------------------

payload = PayloadFormatter.format(
    package
)

print("\nPayload Size:")

print(len(payload))

print("Expected:")

print(PAYLOAD_SIZE)

# --------------------------------------------
# Recover
# --------------------------------------------

recovered_package = PayloadFormatter.recover(
    payload
)

print("\nRecovered Package")

print(recovered_package)

# --------------------------------------------
# Decrypt
# --------------------------------------------

recovered_message = PQCService.decrypt(
    recovered_package,
    secret_key
)

print("\nRecovered Message")

print(recovered_message)

print("\nSuccess:")

print(recovered_message == message)