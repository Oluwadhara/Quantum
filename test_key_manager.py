from crypto.key_manager import KeyManager

# -------------------------------------------------------
# Generate ML-KEM Key Pair
# -------------------------------------------------------

public_key, secret_key = KeyManager.generate_mlkem_keypair()

print("Public Key:", len(public_key))
print("Secret Key:", len(secret_key))

# -------------------------------------------------------
# Encapsulate
# -------------------------------------------------------

kem_ciphertext, sender_secret = KeyManager.encapsulate(
    public_key
)

print("KEM Ciphertext:", len(kem_ciphertext))

# -------------------------------------------------------
# Decapsulate
# -------------------------------------------------------

receiver_secret = KeyManager.decapsulate(
    kem_ciphertext,
    secret_key
)

print("Shared Secret Match:",
      sender_secret == receiver_secret)

# -------------------------------------------------------
# Derive AES Keys
# -------------------------------------------------------

sender_key = KeyManager.derive_aes_key(
    sender_secret
)

receiver_key = KeyManager.derive_aes_key(
    receiver_secret
)

print("AES Key Match:",
      sender_key == receiver_key)

print("AES Key Length:",
      len(sender_key))