// Page-local dictionary (DICT, DICT_SORTED): PLAIN dictionary page plus RLE/bit-packed hybrid indices.
// Chunk dictionaries share the same index layout. The decoder has fast paths for 8- and 16-bit IDs.
#ifndef PAGEENCODE_DETAIL_CODEC_DICT_HPP
#define PAGEENCODE_DETAIL_CODEC_DICT_HPP
#include "../common.hpp"
#include "bitpack.hpp"
#include "rle_bit_packed.hpp"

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
    // key's first slot, and its id or -1 (a lookup that never inserts)
    size_t home(U key) const { return size_t((uint64_t(key) * 0x9E3779B97F4A7C15ull) >> shift); }
    int32_t find(U key) const {
        for (size_t h = home(key);; h = (h + 1) & mask) {
            const Slot& slot = slots[h];
            if (slot.id < 0) return -1;
            if (slot.key == key) return slot.id;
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

// The ids' bit width from their minimal width w, rounded up so that no id straddles a byte: 3 to 4 and 5-7 to 8 in both
// orders, 9-15 to 16 in DICT_SORTED. Other widths stay minimal. Readers take any width up to 32 from the first
// byte of the stream, as Parquet allows. The DICT probe uses the DICT width rule.
inline int dict_id_width(int w, bool sorted) {
    if (w == 3) return 4;
    if (w >= 5 && w <= 7) return 8;
    if (sorted && w >= 9 && w <= 15) return 16;
    return w;
}

// Sorts (order key, id) pairs by key, directly: dictionary values are distinct, so the order is unique and equals the
// indirect comparison sort's. LSD radix sort on 11-bit digits for large dictionaries, skipping digits that all keys
// share (high bits are often constant); std::sort on the pairs for small ones. tmp: scratch.
template <class U>
inline void sort_keys(std::vector<KeyId<U>>& pairs, std::vector<KeyId<U>>& tmp) {
    const size_t m = pairs.size();
    if (m < 1024) {
        std::sort(pairs.begin(), pairs.end(), [](const KeyId<U>& a, const KeyId<U>& b) { return a.key < b.key; });
        return;
    }
    tmp.resize(m);
    KeyId<U>* a = pairs.data();
    KeyId<U>* b = tmp.data();
    constexpr int digit = 11, nb = 1 << digit;
    uint32_t cnt[nb];
    for (int shift = 0; shift < int(sizeof(U)) * 8; shift += digit) {
        std::memset(cnt, 0, sizeof cnt);
        for (size_t j = 0; j < m; ++j) ++cnt[(a[j].key >> shift) & (nb - 1)];
        if (cnt[(a[0].key >> shift) & (nb - 1)] == m) continue;  // every key shares this digit
        uint32_t sum = 0;
        for (int d = 0; d < nb; ++d) {
            const uint32_t c = cnt[d];
            cnt[d] = sum;
            sum += c;
        }
        for (size_t j = 0; j < m; ++j) b[cnt[(a[j].key >> shift) & (nb - 1)]++] = a[j];
        std::swap(a, b);
    }
    if (a != pairs.data()) std::memcpy(pairs.data(), a, m * sizeof(KeyId<U>));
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
        s.pairs.resize(ndv);
        for (size_t j = 0; j < ndv; ++j) s.pairs[j] = {order_key(s.values[j], is_float), uint32_t(j)};
        sort_keys(s.pairs, s.pairs2);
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
    const int w = dict_id_width(ndv > 1 ? bits_for(uint64_t(ndv - 1)) : 0, sorted);
    data.clear();
    data.push_back(uint8_t(w));
    rle_bit_packed_encode(s.idx.data(), n, w, data);
    dict.resize(ndv * sizeof(U));
#if PAGEENCODE_BIG_ENDIAN
    copy_to_le(dict.data(), s.values.data(), ndv);
#else
    if (ndv) std::memcpy(dict.data(), s.values.data(), ndv * sizeof(U));
#endif
}

// Append mode: a page's DICT or DICT_SORTED against a column chunk's dictionary of `before` entries (ChunkDictionary;
// its lookup map `chunk` is only read). dict_lookup, after dict_build (s in first-occurrence order), finds each of the
// page's distinct values in it (look: its chunk id, or -1; fresh: the new ones, in first-occurrence order).
// dict_chunk_finish numbers the new values after the dictionary's entries, in first-occurrence order for DICT and
// ascending for DICT_SORTED, writes the page's ids at dict_id_width of the largest it uses, and puts the new entries
// (PLAIN) in dict. Neither changes s, so one build serves both orders.
template <class U>
struct ChunkScratch {
    std::vector<int32_t> look;
    std::vector<uint32_t> fresh, remap, ids;
    std::vector<KeyId<U>> pairs, pairs2;
    std::vector<U> vals;
};
template <class U>
void dict_lookup(const DictScratch<U>& s, const IdMap<U>& chunk, ChunkScratch<U>& c) {
    const size_t ndv = s.values.size();
    c.look.resize(ndv);
    c.fresh.clear();
    for (size_t j = 0; j < ndv; ++j) {
        if (j + 16 < ndv) __builtin_prefetch(&chunk.slots[chunk.home(s.values[j + 16])]);   // as dict_build
        const int32_t id = chunk.find(s.values[j]);
        c.look[j] = id;
        if (id < 0) c.fresh.push_back(uint32_t(j));
    }
}
template <class U>
void dict_chunk_finish(size_t n, bool sorted, bool is_float, size_t before, const DictScratch<U>& s, ChunkScratch<U>& c,
                       Bytes& data, Bytes& dict) {
    const size_t ndv = s.values.size(), k = c.fresh.size();
    c.remap.resize(ndv);
    c.vals.resize(k);
    uint32_t top = 0;
    for (size_t j = 0; j < ndv; ++j) {
        if (c.look[j] < 0) continue;
        c.remap[j] = uint32_t(c.look[j]);
        top = std::max(top, c.remap[j]);
    }
    if (sorted && k > 1) {   // only the new values are sorted
        c.pairs.resize(k);
        for (size_t r = 0; r < k; ++r) c.pairs[r] = {order_key(s.values[c.fresh[r]], is_float), c.fresh[r]};
        sort_keys(c.pairs, c.pairs2);
        for (size_t r = 0; r < k; ++r) {
            c.remap[c.pairs[r].id] = uint32_t(before + r);
            c.vals[r] = s.values[c.pairs[r].id];
        }
    } else {
        for (size_t r = 0; r < k; ++r) {
            c.remap[c.fresh[r]] = uint32_t(before + r);
            c.vals[r] = s.values[c.fresh[r]];
        }
    }
    if (k) top = std::max(top, uint32_t(before + k - 1));
    c.ids.resize(n);
    for (size_t i = 0; i < n; ++i) c.ids[i] = c.remap[s.idx[i]];
    const int w = dict_id_width(bits_for(top), sorted);
    data.clear();
    data.push_back(uint8_t(w));
    rle_bit_packed_encode(c.ids.data(), n, w, data);
    dict.resize(k * sizeof(U));
#if PAGEENCODE_BIG_ENDIAN
    copy_to_le(dict.data(), c.vals.data(), k);
#else
    if (k) std::memcpy(dict.data(), c.vals.data(), k * sizeof(U));
#endif
}

// Write count copies of v in 16-byte stores.
template <class U>
PAGEENCODE_INLINE void fill_run(U* out, size_t count, U v) {
    typedef U V __attribute__((vector_size(16)));
    constexpr size_t L = 16 / sizeof(U);
    const V x = V{} + v;
    size_t k = 0;
    for (; k + L <= count; k += L) std::memcpy(out + k, &x, 16);
    for (; k < count; ++k) out[k] = v;
}

// dict_decode for ids of 8 or 16 bits (I = uint8_t, uint16_t), the widths dict_id_width writes most: each id read
// straight from its bytes, no bit unpacking, in fixed blocks of 32 (the maximum, then the gather). p: just past the
// width byte. Same checks, results and errors as dict_decode's general path: the literal run's group count and bytes,
// every index below n against the dictionary's size (the last group's padding past n is skipped unchecked), RLE runs,
// the trailing bytes.
template <class U, class I>
void dict_decode_bytes(const uint8_t* p, const uint8_t* end, const uint8_t* dict, size_t ndv, size_t n, U* out) {
    constexpr int w = int(sizeof(I) * 8);
    const bool check = (uint64_t(1) << w) > ndv;
#if PAGEENCODE_BIG_ENDIAN
    auto dv = [dict](size_t j) { return load_le<U>(dict + j * sizeof(U)); };
    auto id = [](const uint8_t* q) { return I(load_le<I>(q)); };
#else
    auto dv = [dict](size_t j) { U x; std::memcpy(&x, dict + j * sizeof(U), sizeof(U)); return x; };
    auto id = [](const uint8_t* q) { I x; std::memcpy(&x, q, sizeof(I)); return x; };
#endif
    size_t i = 0;
    while (i < n) {
        const uint64_t h = get_var(p, end);
        if (h & 1) {
            const uint64_t groups = h >> 1;
            if (groups == 0 || groups > (n - i + 7) / 8) fail("bad dictionary literal run");
            const size_t count = size_t(groups) * 8;
            if (size_t(end - p) < count * sizeof(I)) fail("truncated dictionary literal run");
            const size_t take = std::min(count, n - i);
            size_t k = 0;
            for (; k + 32 <= take; k += 32) {   // a whole block of 32: fixed-length loops
                const uint8_t* q = p + k * sizeof(I);
                if (check) {
                    I mx = 0;
                    for (size_t j = 0; j < 32; ++j) mx = std::max(mx, id(q + j * sizeof(I)));
                    if (size_t(mx) >= ndv) fail("dictionary index out of range");
                }
                for (size_t j = 0; j < 32; ++j) out[i + k + j] = dv(id(q + j * sizeof(I)));
            }
            if (k < take) {
                const uint8_t* q = p + k * sizeof(I);
                const size_t r = take - k;
                if (check) {
                    I mx = 0;
                    for (size_t j = 0; j < r; ++j) mx = std::max(mx, id(q + j * sizeof(I)));
                    if (size_t(mx) >= ndv) fail("dictionary index out of range");
                }
                for (size_t j = 0; j < r; ++j) out[i + k + j] = dv(id(q + j * sizeof(I)));
            }
            p += count * sizeof(I);
            i += take;
        } else {
            const uint64_t count = h >> 1;
            const size_t bytes = sizeof(I);
            if (count == 0 || count > n - i) fail("bad dictionary RLE run");
            if (size_t(end - p) < bytes) fail("truncated dictionary RLE run");
#if PAGEENCODE_BIG_ENDIAN
            const uint32_t value = uint32_t(load_le_low(p, bytes));
#else
            uint32_t value = 0;
            std::memcpy(&value, p, bytes);
#endif
            p += bytes;
            if (value >= ndv) fail("dictionary index out of range");
            fill_run(out + i, size_t(count), dv(value));
            i += size_t(count);
        }
    }
    if (p != end) fail("trailing dictionary data bytes");
}

// dict, dict_size: the dictionary page's PLAIN values, a byte stream (any alignment: values are loaded with
// memcpy). Every index is checked against the dictionary's size; runs may not extend past n, except the last
// bit-packed group's padding (at most 7 values). Ids of 8 or 16 bits go to dict_decode_bytes; every other width up to
// 32 is read here.
template <class U>
void dict_decode(const uint8_t* p, size_t size, const uint8_t* dict, size_t dict_size, size_t n, U* out) {
    const uint8_t* end = p + size;
    if (p >= end) fail("empty dictionary data page");
    if (dict_size % sizeof(U)) fail("dictionary size is not a whole number of values");
    const size_t ndv = dict_size / sizeof(U);
    const int w = *p++;
    if (w > 32) fail("bad dictionary index width");
    if (w == 8) return dict_decode_bytes<U, uint8_t>(p, end, dict, ndv, n, out);
    if (w == 16) return dict_decode_bytes<U, uint16_t>(p, end, dict, ndv, n, out);
    // indices of w bits are all below ndv when 2^w <= ndv; otherwise each is checked
    const bool check = w == 32 || (uint64_t(1) << w) > ndv;
#if PAGEENCODE_BIG_ENDIAN
    auto dv = [dict](size_t j) { return load_le<U>(dict + j * sizeof(U)); };
#else
    auto dv = [dict](size_t j) { U x; std::memcpy(&x, dict + j * sizeof(U), sizeof(U)); return x; };
#endif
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
#if PAGEENCODE_BIG_ENDIAN
            const uint32_t value = uint32_t(load_le_low(p, bytes));
#else
            uint32_t value = 0;
            std::memcpy(&value, p, bytes);
#endif
            p += bytes;
            if (value >= ndv) fail("dictionary index out of range");
            fill_run(out + i, size_t(count), dv(value));
            i += size_t(count);
        }
    }
    if (p != end) fail("trailing dictionary data bytes");
}


}  // namespace codec
}  // namespace detail
}  // namespace pageencode

#endif  // PAGEENCODE_DETAIL_CODEC_DICT_HPP
