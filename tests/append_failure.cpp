// A caller can retry a failed page without carrying its dictionary entries into the next page.
// Fail each allocation in turn. The allocation hook is local to this test executable.
#include <pageencode/pageencode.hpp>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

static thread_local int fail_after = -1;

// Keep the replacement pair visible to the compiler as operator new and operator delete.
[[gnu::noinline]] void* operator new(std::size_t bytes) {
  if (fail_after >= 0 && fail_after-- == 0) throw std::bad_alloc();
  if (void* ptr = std::malloc(bytes ? bytes : 1)) return ptr;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* ptr) noexcept { std::free(ptr); }
[[gnu::noinline]] void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }

int main() {
  using namespace pageencode;
  const int64_t initial[] = {4, 6};
  const Page first{PhysicalType::Int64, initial, nullptr, 2, 0, false};
  std::vector<int64_t> values;
  std::vector<uint8_t> valid(512, 0);
  const size_t rows = valid.size() * 8;
  for (size_t i = 0; i < rows; ++i) {
    if (i % 91 < 43) continue;
    valid[i / 8] |= uint8_t(1u << (i % 8));
    values.push_back(int64_t(i % 17));
  }
  const Page next{PhysicalType::Int64, values.data(), valid.data(), rows, rows - values.size(), true};

  for (int budget = 0; ; ++budget) {
    Encoder encoder;
    ChunkDictionary dictionary(PhysicalType::Int64);
    encoder.encode(first, Encoding::Dictionary, dictionary);
    fail_after = budget;
    bool failed = false;
    try { encoder.encode(next, Encoding::Dictionary, dictionary); }
    catch (const std::bad_alloc&) { failed = true; }
    fail_after = -1;
    if (!failed) {
      std::printf("shared dictionary: retried after %d allocation failures\n", budget);
      return 0;
    }
    if (dictionary.size() != 2 || !dictionary.sorted()) {
      std::fprintf(stderr, "failed page changed the dictionary at allocation %d\n", budget);
      return 1;
    }
    auto page = encoder.encode(next, Encoding::Dictionary, dictionary);
    page.dictionary = dictionary.values();
    std::vector<int64_t> decoded(values.size());
    std::vector<uint8_t> bitmap(Decoder::validity_bytes(rows));
    Decoder().decode(page, decoded.data(), bitmap.data());
    if (decoded != values || !std::equal(valid.begin(), valid.end(), bitmap.begin())) return 1;
  }
}
