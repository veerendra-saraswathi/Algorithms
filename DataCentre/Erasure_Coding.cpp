// C++ rolling hash update
uint64_t hash_value; // Current hash
uint64_t power_m;    // Precomputed power_m = prime^(window_size - 1)
uint8_t old_byte;    // Byte leaving the window
uint8_t new_byte;    // Byte entering the window

// Update the hash in O(1) time
hash_value = (hash_value - old_byte * power_m) * PRIME_BASE + new_byte;

#include <zstd.h> // Example using Zstd

// Source data and size
const void* src = ...;
size_t srcSize = ...;

// Determine required destination buffer size
size_t const cBuffSize = ZSTD_compressBound(srcSize);
std::vector<uint8_t> dst(cBuffSize);

// Perform compression
size_t const compressedSize = ZSTD_compress(dst.data(), cBuffSize, src, srcSize, 1 /* compression level */);

if (ZSTD_isError(compressedSize)) {
    // Handle error
}