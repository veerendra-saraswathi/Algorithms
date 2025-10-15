##Erasure Coding (Reed-Solomon) Python Example
## This example uses the zfec library to demonstrate how to encode a piece of data into multiple chunks and then reconstruct the original data even if some chunks are lost (fault tolerance).

##Prerequisites (Installation)
##To run this code, you need to install the zfec library:

# Bash

#pip install zfec
#Python Program
#Python

import zfec
import os

def reed_solomon_encoding_decoding(data_string, k_data_chunks, m_parity_chunks):
    """
    Demonstrates the Erasure Coding process using the zfec (Reed-Solomon) library.

    Args:
        data_string (str): The original data to be protected.
        k_data_chunks (int): The number of original data chunks (k).
        m_parity_chunks (int): The number of redundant parity chunks (m).
    """
    print(f"--- Configuration ---")
    print(f"Data Chunks (k): {k_data_chunks}")
    print(f"Parity Chunks (m): {m_parity_chunks}")
    
    # Total chunks created (n)
    n_total_chunks = k_data_chunks + m_parity_chunks
    # The minimum number of chunks required for recovery is k
    required_chunks = k_data_chunks
    print(f"Total Chunks (n): {n_total_chunks}")
    print(f"Recovery Threshold (k): {required_chunks}\n")
    
    original_data = data_string.encode('utf-8')
    
    # 1. ENCODING
    print(f"1. ENCODING: Splitting data into {n_total_chunks} chunks...")
    
    # Create the encoder object
    encoder = zfec.Encoder(k_data_chunks, n_total_chunks)
    
    # Encode the data
    all_chunks = encoder.encode(original_data)
    
    print(f"Original Data Size: {len(original_data)} bytes")
    # Show the size of the resulting chunks
    print(f"Chunk Size: {len(all_chunks[0])} bytes")
    print(f"Created {len(all_chunks)} total chunks (k data + m parity).\n")


    # 2. SIMULATE DATA LOSS (FAULT TOLERANCE)
    # We deliberately 'lose' some chunks, but keep enough for recovery (k).
    
    # Keep only the first 'k' chunks, demonstrating loss of 'm' chunks
    num_lost = n_total_chunks - required_chunks
    retained_chunks = all_chunks[:required_chunks]
    
    print(f"2. DATA LOSS SIMULATION:")
    print(f"   -> Retaining {required_chunks} chunks (data indices 0 to {required_chunks - 1}).")
    print(f"   -> Losing {num_lost} chunks (the last {num_lost} parity chunks).")
    
    # Get the indices of the retained chunks (required for decoding)
    retained_indices = list(range(required_chunks))
    
    
    # 3. DECODING (RECOVERY)
    print(f"\n3. DECODING: Reconstructing data from retained chunks...")
    
    # Create the decoder object
    decoder = zfec.Decoder(k_data_chunks, n_total_chunks)
    
    # Recover the original data
    try:
        reconstructed_data = decoder.decode(retained_chunks, retained_indices)
        
        # Check if the recovery was successful
        if reconstructed_data == original_data:
            print("✅ SUCCESS: Data successfully reconstructed from the remaining chunks.")
            print(f"Reconstructed Data: {reconstructed_data.decode('utf-8')}")
        else:
            print("❌ ERROR: Data reconstruction failed.")
            
    except zfec.DecoderError as e:
        print(f"❌ DECODER ERROR: Failed to decode. This may happen if < k chunks are retained. Error: {e}")


# --- Run the Example ---
# Data will be split into k=4 data chunks and m=2 parity chunks.
# A total of n=6 chunks are created.
# We can lose up to m=2 chunks and still recover the data (k=4 required).
EXAMPLE_DATA = "This is a key piece of data for the STaaS system that needs to be fault-tolerant."

reed_solomon_encoding_decoding(
    data_string=EXAMPLE_DATA, 
    k_data_chunks=4, 
    m_parity_chunks=2
)
#Explanation
#Encoding: The Encoder takes the original data and, using linear algebra over a finite field, generates k data chunks and m parity chunks (total n=k+m). For fault tolerance, these n chunks are distributed across different storage nodes/disks.

# Fault Tolerance: The key property of (n,k) Reed-Solomon coding is that the original data can be recovered from any subset of k chunks. This means the system can tolerate the loss of up to m=n−k chunks.

# Decoding: The Decoder takes the retained chunks and their original indices and mathematically reverses the encoding process to reconstruct the original data, effectively "filling in" the missing chunks.