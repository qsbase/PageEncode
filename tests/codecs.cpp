#include <pageencode/detail/codec/alp.hpp>
#include <pageencode/detail/codec/bitpack.hpp>
#include <pageencode/detail/codec/bss.hpp>
#include <pageencode/detail/codec/dbp.hpp>
#include <pageencode/detail/codec/dict.hpp>

#include <array>

int main() {
    std::array<uint32_t, 32> values{};
    for (unsigned i = 0; i < values.size(); ++i) values[i] = i % 4;
    std::array<uint8_t, 8> packed{};
    auto end = pageencode::detail::codec::pack32_w<uint32_t, 2>(values.data(), packed.data());
    if (end != packed.data() + packed.size()) return 1;
    for (auto byte : packed) if (byte != 0xe4) return 1;
    return 0;
}
