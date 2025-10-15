## AES-GCM Encryption: Secures data across platform; compliance with Indian laws. Python: Yes, cryptography lib.
## I'll generate a Python program, aes_gcm_encryptor.py, using the industry-standard cryptography library to demonstrate key generation, encryption, and decryption using AES-GCM.

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.backends import default_backend
import os
import secrets

# AES-256 requires a 32-byte (256-bit) key
AES_KEY_SIZE = 32 
# GCM uses a 12-byte (96-bit) nonce/IV for maximum security and performance
GCM_NONCE_SIZE = 12 
# The authentication tag size is typically 16 bytes
GCM_TAG_SIZE = 16 

def generate_aes_key():
    """Generates a secure, random 256-bit AES key."""
    return secrets.token_bytes(AES_KEY_SIZE)

def encrypt_data_aes_gcm(key, plaintext, associated_data=b''):
    """
    Encrypts data using AES-256-GCM.
    
    Returns: nonce + ciphertext + authentication_tag.
    The nonce is prepended to the ciphertext for easy storage/transmission.
    """
    # Generate a random, unique nonce for this encryption operation
    nonce = os.urandom(GCM_NONCE_SIZE)
    
    # Initialize the cipher object with AES algorithm and GCM mode
    cipher = Cipher(algorithms.AES(key), modes.GCM(nonce), backend=default_backend())
    
    encryptor = cipher.encryptor()
    
    # Authenticated Data (optional): This data is authenticated but NOT encrypted.
    # It must be provided during both encryption and decryption.
    encryptor.authenticate_additional_data(associated_data)
    
    # Encrypt the plaintext
    ciphertext = encryptor.update(plaintext) + encryptor.finalize()
    
    # The authentication tag is generated after finalization
    tag = encryptor.tag
    
    # Return all necessary components for decryption
    return nonce + ciphertext + tag

def decrypt_data_aes_gcm(key, encrypted_data_with_tag, associated_data=b''):
    """
    Decrypts AES-256-GCM data and verifies the authentication tag.
    
    Raises: cryptography.exceptions.InvalidTag if data or tag is tampered with.
    """
    
    # 1. Separate components: nonce, ciphertext, and tag
    nonce = encrypted_data_with_tag[:GCM_NONCE_SIZE]
    tag = encrypted_data_with_tag[-GCM_TAG_SIZE:]
    ciphertext = encrypted_data_with_tag[GCM_NONCE_SIZE:-GCM_TAG_SIZE]
    
    # 2. Initialize the decryptor
    # The tag must be provided to the GCM mode during initialization
    cipher = Cipher(algorithms.AES(key), modes.GCM(nonce, tag), backend=default_backend())
    
    decryptor = cipher.decryptor()
    
    # 3. Authenticate Associated Data (MUST match the encryption step)
    decryptor.authenticate_additional_data(associated_data)
    
    # 4. Decrypt and finalize (verification happens here)
    plaintext = decryptor.update(ciphertext) + decryptor.finalize()
    
    return plaintext.decode('utf-8')


# --- Demonstration ---

if __name__ == "__main__":
    
    # Step 1: Generate Key (Store this securely! Never store it with the data!)
    SECRET_KEY = generate_aes_key()
    print("--- AES-GCM Encryption/Decryption Simulation ---")
    print(f"Generated AES Key (256-bit): {SECRET_KEY.hex()[:32]}...")
    
    # Data to encrypt
    original_data = "This is highly sensitive cloud platform configuration data."
    
    # Associated Data (e.g., a non-sensitive transaction ID that proves message authenticity)
    AUTH_ID = b'Transaction_XYZ_123'
    
    # Step 2: Encryption
    encrypted_payload = encrypt_data_aes_gcm(
        SECRET_KEY, 
        original_data.encode('utf-8'), 
        associated_data=AUTH_ID
    )
    
    print(f"\nOriginal Data: '{original_data}'")
    print(f"Encrypted Payload Size: {len(encrypted_payload)} bytes")
    print(f"Encrypted Payload (Nonce+Ciphertext+Tag): {encrypted_payload.hex()[:60]}...")
    
    # Step 3: Decryption (Successful Case)
    try:
        decrypted_data = decrypt_data_aes_gcm(SECRET_KEY, encrypted_payload, associated_data=AUTH_ID)
        print("\n[SUCCESS] Decryption Verification:")
        print(f"Decrypted Data: '{decrypted_data}'")
        print(f"Match Original: {decrypted_data == original_data}")
    except Exception as e:
        print(f"[ERROR] Decryption failed unexpectedly: {e}")


    # Step 4: Tampering Test (Failed Decryption due to Integrity Check)
    print("\n" + "="*50)
    print("TAMPERING TEST: Change one byte of the ciphertext...")
    
    # Tamper with the ciphertext (e.g., change the first byte of the ciphertext part)
    tampered_payload_list = list(encrypted_payload)
    # The ciphertext starts at index 12 (GCM_NONCE_SIZE)
    tampered_payload_list[GCM_NONCE_SIZE] = (tampered_payload_list[GCM_NONCE_SIZE] + 1) % 256 
    tampered_payload = bytes(tampered_payload_list)

    try:
        decrypt_data_aes_gcm(SECRET_KEY, tampered_payload, associated_data=AUTH_ID)
    except Exception as e:
        # AES-GCM must raise an InvalidTag error if any part (ciphertext, tag, or AD) is modified
        print(f"[SUCCESSFUL FAILURE] Decryption failed as expected.")
        print(f"Error Type: {type(e).__name__} -> Data was successfully detected as compromised.")

## his file, aes_gcm_encryptor.py, implements the full AES-GCM workflow:

##Key Generation: A secure 256-bit key is generated.

##Encryption: It creates a unique Nonce (Initialization Vector), encrypts the plaintext, and generates an Authentication Tag.

##Decryption: It uses the key and nonce to decrypt the ciphertext and uses the authentication tag to verify integrity.

##Security Guarantee: The tampering test successfully shows that changing just one byte of the encrypted data causes the decryption to fail with an InvalidTag exception, confirming that the data's integrity is protected.

##This program provides the strong, authenticated encryption scheme you need for platform-wide security and compliance.
