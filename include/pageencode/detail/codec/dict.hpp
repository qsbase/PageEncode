#pragma once
#include "../common.hpp"
#include "bitpack.hpp"

namespace pageencode {
namespace detail {
namespace codec {
// --------------------------------------------------------------------- DICT

// Open-addressing map from a value's bit pattern to its dictionary id (ids
// are insertion order). Key and id share a slot, so a probe touches one cache
// line. It starts small and grows: load <= 1/8 up to 64K slots (probe-length
// mispredictions dominate there), then load <= 1/2 (memory dominates).
template <class U>
struct IdMap {
    struct Slot {
        U key;
        int32_t id;
    };
    std::vector<Slot> slots;
    size_t mask = 0, count = 0;
    int lg = 0, shift = 0;
    void init(int log_cap) {
        const size_t cap = size_t(1) << log_cap;
        slots.assign(cap, Slot{U(0), -1});
        mask = cap - 1;
        lg = log_cap;
        shift = 64 - log_cap;
        count = 0;
    }
    static size_t load_factor(size_t cap) { return cap <= (size_t(1) << 16) ? 8 : 2; }
    void reset(size_t expected) {
        int l = 6;
        while ((size_t(1) << l) < load_factor(size_t(1) << l) * expected) ++l;
        init(l);
    }
    int32_t find_or_insert(U key, int32_t next, bool& inserted) {
        size_t h = size_t((uint64_t(key) * 0x9E3779B97F4A7C15ull) >> shift);
        for (;;) {
            Slot& slot = slots[h];
            if (slot.id < 0) {
                slot.key = key;
                slot.id = next;
                inserted = true;
                ++count;
                return next;
            }
            if (slot.key == key) {
                inserted = false;
                return slot.id;
            }
            h = (h + 1) & mask;
        }
    }
    bool full() const { return load_factor(mask + 1) * count > mask + 1; }
    // the dictionary so far (n values) into a larger table: double it; past 2^12 slots grow 8x at once (up to what the
    // page's page_n values could need), since a page with that many distinct values usually has many more and each
    // doubling re-inserts the whole dictionary
    void grow(const U* values, size_t n, size_t page_n) {
        int l = lg + 1;
        if (lg >= 12) {
            int full = lg; while ((size_t(1) << full) < load_factor(size_t(1) << full) * page_n) ++full;
            l = std::min(lg + 3, std::max(full, lg + 1));
        }
        init(l);
        bool inserted;
        for (size_t i = 0; i < n; ++i) find_or_insert(values[i], int32_t(i), inserted);
    }
};

template <class U>
struct KeyId {
    U key;
    uint32_t id;
};

template <class U>
struct DictScratch {
    IdMap<U> map;
    bool sorted = false;   // values and idx are in sorted order (sorted_values then holds first-occurrence order)
    std::vector<U> values, sorted_values;
    std::vector<uint32_t> idx, perm, rank;
    std::vector<KeyId<U>> pairs, pairs2;
};

// Sort key giving numeric order: offset binary for integers, the usual total
// order for IEEE doubles (NaNs at the ends, -0 before +0).
template <class U>
inline U order_key(U bits, bool is_float) {
    constexpr U sign = U(1) << (sizeof(U) * 8 - 1);
    if (!is_float) return bits ^ sign;
    return (bits & sign) ? U(~bits) : U(bits | sign);
}

inline void hybrid_encode(const uint32_t* idx, size_t n, int w, Bytes& out) {
    constexpr size_t literal_cap = 504;
    uint32_t lit[literal_cap + 32];
    size_t lit_n = 0;
    const auto& pack = pack_table<uint32_t>();
    const size_t value_bytes = (size_t(w) + 7) / 8;
    auto flush = [&]() {
        if (!lit_n) return;
        while (lit_n % 8) lit[lit_n++] = 0;
        put_var(out, (uint64_t(lit_n / 8) << 1) | 1);
        const size_t at = out.size();
        out.resize(at + lit_n / 8 * size_t(w));
        uint8_t* p = out.data() + at;
        size_t j = 0;
        for (; j + 32 <= lit_n; j += 32) p = pack[size_t(w)](lit + j, p);
        if (j < lit_n) {
            uint32_t tmp[32] = {};
            std::copy(lit + j, lit + lit_n, tmp);
            uint8_t buf[4 * 32 + 8];
            pack[size_t(w)](tmp, buf);
            std::memcpy(p, buf, (lit_n - j) * size_t(w) / 8);
        }
        lit_n = 0;
    };
    size_t i = 0, next_check = 0;
    while (i < n) {
        // Fast path: 32 values with no two equal neighbours (idx[i..i+32]) are all runs of one, so they join the
        // literals exactly as the per-value steps below would. Branch-free check, then block copies up to the cap.
        if (i >= next_check && i + 32 < n) {
            uint32_t eq = 0;
            for (size_t k = 0; k < 32; ++k) eq |= uint32_t(idx[i + k] == idx[i + k + 1]);
            if (!eq) {
                size_t k = 0;
                while (k < 32) {
                    const size_t take = std::min<size_t>(32 - k, literal_cap - lit_n);
                    std::memcpy(lit + lit_n, idx + i + k, take * 4);
                    lit_n += take;
                    k += take;
                    if (lit_n == literal_cap) flush();
                }
                i += 32;
                continue;
            }
            next_check = i + 32;  // a run nearby: per-value steps for this stretch
        }
        const uint32_t value = idx[i];
        if (i + 1 < n && idx[i + 1] != value) {  // a run of one joins the literals
            lit[lit_n++] = value;
            if (lit_n == literal_cap) flush();
            ++i;
            continue;
        }
        size_t end = i + 1;
        while (end < n && idx[end] == value) ++end;
        size_t run = end - i;
        if (lit_n % 8) {  // finish the open literal group first
            const size_t take = std::min(run, 8 - lit_n % 8);
            for (size_t t = 0; t < take; ++t) lit[lit_n++] = value;
            run -= take;
            if (lit_n == literal_cap) flush();
        }
        if (run >= 8) {
            flush();
            put_var(out, uint64_t(run) << 1);
            for (size_t b = 0; b < value_bytes; ++b) out.push_back(uint8_t(value >> (8 * b)));
        } else {
            for (size_t t = 0; t < run; ++t) {
                lit[lit_n++] = value;
                if (lit_n == literal_cap) flush();
            }
        }
        i = end;
    }
    flush();
}

// data = [1 byte bit width][RLE/bit-packed hybrid indices]; dict = PLAIN values.
template <class U>
void dict_finish(size_t n, bool sorted, bool is_float, DictScratch<U>& s, Bytes& data, Bytes& dict);

// DICT or DICT_SORTED: the dictionary in first-occurrence order and each value's id (dict_build), then for
// DICT_SORTED the dictionary sorted and the ids remapped, and the encoding (dict_finish).
template <class U>
void dict_build(const U* v, size_t n, DictScratch<U>& s);
template <class U>
void dict_encode(const U* v, size_t n, bool sorted, bool is_float, DictScratch<U>& s, Bytes& data, Bytes& dict) {
    dict_build(v, n, s);
    dict_finish(n, sorted, is_float, s, data, dict);
}

template <class U>
void dict_build(const U* v, size_t n, DictScratch<U>& s) {
    s.values.clear(); s.sorted = false;
    s.idx.resize(n);
    s.map.reset(std::min<size_t>(n, 256));
    for (size_t i = 0; i < n; ++i) {
        // Every value is looked up (skipping repeats of the previous value cost more in mispredicted branches than
        // it saved), and the slot of the value 16 ahead is prefetched (helps once the map outgrows the cache).
        if (i + 16 < n) __builtin_prefetch(&s.map.slots[size_t((uint64_t(v[i + 16]) * 0x9E3779B97F4A7C15ull) >> s.map.shift)]);
        bool inserted;
        const int32_t id = s.map.find_or_insert(v[i], int32_t(s.values.size()), inserted);
        if (inserted) {
            s.values.push_back(v[i]);
            if (s.map.full()) s.map.grow(s.values.data(), s.values.size(), n);
        }
        s.idx[i] = uint32_t(id);
    }
}

// The encoding from dict_build's state, in either order: the state is brought to the order asked for, then emitted. So
// after one dictionary encode of a page the other follows without building the dictionary again: DICT_SORTED sorts
// it (a radix sort and an id remap), DICT unsorts it (an id gather through the sort's permutation).
template <class U>
void dict_finish(size_t n, bool sorted, bool is_float, DictScratch<U>& s, Bytes& data, Bytes& dict) {
    const size_t ndv = s.values.size();
    if (!sorted && s.sorted) {   // back to first-occurrence order: pairs[j].id is the original id of sorted rank j
        for (size_t i = 0; i < n; ++i) s.idx[i] = s.pairs[s.idx[i]].id;
        s.values.swap(s.sorted_values);
        s.sorted = false;
    }
    if (sorted && !s.sorted && ndv > 1) {
        // Sort (order key, id) pairs directly: dictionary values are distinct, so the order is unique and equals the
        // indirect comparison sort's. LSD radix sort on 11-bit digits for large dictionaries, skipping digits that all
        // keys share (high bits are often constant); std::sort on the pairs for small ones.
        s.pairs.resize(ndv);
        for (size_t j = 0; j < ndv; ++j) s.pairs[j] = {order_key(s.values[j], is_float), uint32_t(j)};
        if (ndv < 1024) {
            std::sort(s.pairs.begin(), s.pairs.end(), [](const KeyId<U>& a, const KeyId<U>& b) { return a.key < b.key; });
        } else {
            s.pairs2.resize(ndv);
            KeyId<U>* a = s.pairs.data();
            KeyId<U>* b = s.pairs2.data();
            constexpr int digit = 11, nb = 1 << digit;
            uint32_t cnt[nb];
            for (int shift = 0; shift < int(sizeof(U)) * 8; shift += digit) {
                std::memset(cnt, 0, sizeof cnt);
                for (size_t j = 0; j < ndv; ++j) ++cnt[(a[j].key >> shift) & (nb - 1)];
                if (cnt[(a[0].key >> shift) & (nb - 1)] == ndv) continue;  // every key shares this digit
                uint32_t sum = 0;
                for (int d = 0; d < nb; ++d) {
                    const uint32_t c = cnt[d];
                    cnt[d] = sum;
                    sum += c;
                }
                for (size_t j = 0; j < ndv; ++j) b[cnt[(a[j].key >> shift) & (nb - 1)]++] = a[j];
                std::swap(a, b);
            }
            if (a != s.pairs.data()) std::memcpy(s.pairs.data(), a, ndv * sizeof(KeyId<U>));
        }
        s.rank.resize(ndv);
        s.sorted_values.resize(ndv);
        for (size_t j = 0; j < ndv; ++j) {
            const uint32_t id = s.pairs[j].id;
            s.rank[id] = uint32_t(j);
            s.sorted_values[j] = s.values[id];
        }
        s.values.swap(s.sorted_values);
        for (size_t i = 0; i < n; ++i) s.idx[i] = s.rank[s.idx[i]];
        s.sorted = true;
    }
    const int w = ndv > 1 ? bits_for(uint64_t(ndv - 1)) : 0;
    data.clear();
    data.push_back(uint8_t(w));
    hybrid_encode(s.idx.data(), n, w, data);
    dict.resize(ndv * sizeof(U));
    if (ndv) std::memcpy(dict.data(), s.values.data(), ndv * sizeof(U));
}

// dict, dict_size: the dictionary page's PLAIN values, a byte stream (any alignment: values are loaded with
// memcpy). Every index is checked against the dictionary's size; runs may not extend past n, except the last
// bit-packed group's padding (at most 7 values).
template <class U>
void dict_decode(const uint8_t* p, size_t size, const uint8_t* dict, size_t dict_size, size_t n, U* out) {
    const uint8_t* end = p + size;
    if (p >= end) fail("empty dictionary data page");
    if (dict_size % sizeof(U)) fail("dictionary size is not a whole number of values");
    const size_t ndv = dict_size / sizeof(U);
    const int w = *p++;
    if (w > 32) fail("bad dictionary index width");
    // indices of w bits are all below ndv when 2^w <= ndv; otherwise each is checked
    const bool check = w == 32 || (uint64_t(1) << w) > ndv;
    auto dv = [dict](size_t j) { U x; std::memcpy(&x, dict + j * sizeof(U), sizeof(U)); return x; };
    const auto& unpack = unpack_table<uint32_t>();
    uint32_t buf[32];
    size_t i = 0;
    while (i < n) {
        const uint64_t h = get_var(p, end);
        if (h & 1) {
            const uint64_t groups = h >> 1;
            if (groups == 0 || groups > (n - i + 7) / 8) fail("bad dictionary literal run");
            const size_t count = size_t(groups) * 8;
            if (size_t(end - p) < size_t(groups) * size_t(w)) fail("truncated dictionary literal run");
            size_t done = 0;
            while (done < count && i < n) {
                const size_t chunk = std::min<size_t>(32, count - done);
                if (chunk == 32) {
                    p = unpack[size_t(w)](p, buf);
                } else {
                    unpack_tail<uint32_t>(p, chunk, w, buf);
                    p += chunk * size_t(w) / 8;
                }
                const size_t take = std::min(chunk, n - i);
                if (take == 32) {   // a whole group of 32: fixed-length loops
                    if (check) {
                        uint32_t mx = 0;
                        for (size_t k = 0; k < 32; ++k) mx = std::max(mx, buf[k]);
                        if (mx >= ndv) fail("dictionary index out of range");
                    }
                    for (size_t k = 0; k < 32; ++k) out[i + k] = dv(buf[k]);
                } else {
                    if (check) {
                        uint32_t mx = 0;
                        for (size_t k = 0; k < take; ++k) mx = std::max(mx, buf[k]);
                        if (mx >= ndv) fail("dictionary index out of range");
                    }
                    for (size_t k = 0; k < take; ++k) out[i + k] = dv(buf[k]);
                }
                i += take;
                done += chunk;
            }
            if (done < count) p += (count - done) * size_t(w) / 8;  // padding past n
        } else {
            const uint64_t count = h >> 1;
            const size_t bytes = (size_t(w) + 7) / 8;
            if (count == 0 || count > n - i) fail("bad dictionary RLE run");
            if (size_t(end - p) < bytes) fail("truncated dictionary RLE run");
            uint32_t value = 0;
            std::memcpy(&value, p, bytes);
            p += bytes;
            if (value >= ndv) fail("dictionary index out of range");
            std::fill(out + i, out + i + count, dv(value));
            i += size_t(count);
        }
    }
    if (p != end) fail("trailing dictionary data bytes");
}


}  // namespace codec
}  // namespace detail
}  // namespace pageencode
