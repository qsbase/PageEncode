#pragma once
#include <cstdint>
#include <cstring>

namespace pageencode::detail::codec {
// Pack 32 values of W bits (LSB first) into exactly 4 * W bytes. Values must
// fit in W bits.
template <class U, int W>
uint8_t* pack32_w(const U* in, uint8_t* out) {
    if constexpr (W == 0) {
        return out;
    } else if constexpr (W == int(sizeof(U) * 8)) {
        std::memcpy(out, in, 32 * sizeof(U));
        return out + 32 * sizeof(U);
    } else {
        uint64_t acc = 0;
        unsigned bits = 0;
        // Fully unrolled, the bit offsets are compile-time constants.
#pragma GCC unroll 32
        for (int i = 0; i < 32; ++i) {
            const uint64_t v = uint64_t(in[i]);
            acc |= v << bits;
            const unsigned total = bits + unsigned(W);
            if (total >= 64) {
                std::memcpy(out, &acc, 8);
                out += 8;
                acc = bits ? (v >> (64 - bits)) : 0;
                bits = total - 64;
            } else {
                bits = total;
            }
        }
        if (bits) {  // 32 * W bits leave 0 or 32 bits here
            std::memcpy(out, &acc, bits / 8);
            out += bits / 8;
        }
        return out;
    }
}

} // namespace pageencode::detail::codec
