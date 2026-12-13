#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace qwengine::kernels::detail {

// Each 16-row tile groups the bytes for one K=128 slice together. The
// packed codes (64 bytes) and scales (8 bytes) stay in separate arrays.
template <int K, int Bytes, bool Tiled>
#ifdef __CUDACC__
__host__ __device__
#endif
constexpr std::size_t expert_byte(std::size_t row, int col) {
    static_assert(K % 128 == 0 && (Bytes == 64 || Bytes == 8));
    constexpr int row_bytes = (K / 128) * Bytes;
    if constexpr (!Tiled) return row * row_bytes + col;
    return (row / 16) * (16 * row_bytes) + (col / Bytes) * (16 * Bytes) +
           (row % 16) * Bytes + col % Bytes;
}

template <int K, int Bytes>
inline void copy_expert_row(std::uint8_t* dst, std::size_t row, const std::uint8_t* src, bool tiled) {
    constexpr int row_bytes = (K / 128) * Bytes;
    if (!tiled) {
        std::memcpy(dst + row * row_bytes, src, row_bytes);
        return;
    }
    for (int c = 0; c < row_bytes; c += Bytes) {
        std::memcpy(dst + expert_byte<K, Bytes, true>(row, c), src + c, Bytes);
    }
}

}  // namespace qwengine::kernels::detail
