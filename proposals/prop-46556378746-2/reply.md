```hypothesis
We propose a 3-gram backoff model (label-ngram3) that predicts the next character using only the last 3 bytes of context. It stores the most frequent next character for each seen 1-, 2-, and 3-gram in compact hash tables with linear probing. This captures strong local dependencies in text more efficiently than a linear model over 16 bytes, while inference requires only a few fast hash lookups. If it fails to beat label-linear, it suggests longer-range context (beyond 3 bytes) is essential for this task.
```

```python
import json, struct, sys
import numpy as np

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def next_pow2(x):
    return 1 << (x - 1).bit_length()

def build_hash_table(keys, values, load_factor=0.5):
    """keys: list of uint32, values: list of uint8. Returns (table_size, keys_arr, vals_arr)."""
    n = len(keys)
    size = next_pow2(int(n / load_factor) + 1)
    k_arr = np.full(size, 0xFFFFFFFF, dtype=np.uint32)
    v_arr = np.zeros(size, dtype=np.uint8)
    # deterministic insertion: sort by key
    order = np.argsort(keys)
    for idx in order:
        key = keys[idx]
        val = values[idx]
        h = (key * 0x9E3779B1) & (size - 1)
        while k_arr[h] != 0xFFFFFFFF:
            h = (h + 1) & (size - 1)
        k_arr[h] = key
        v_arr[h] = val
    return size, k_arr, v_arr

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65

    # Count frequencies for contexts of length 1,2,3 (last 1,2,3 bytes)
    # We'll use dictionaries: key (uint32) -> array of 65 counts
    from collections import defaultdict
    counts = {1: defaultdict(lambda: np.zeros(C, dtype=np.int32)),
              2: defaultdict(lambda: np.zeros(C, dtype=np.int32)),
              3: defaultdict(lambda: np.zeros(C, dtype=np.int32))}

    for xi, yi in zip(X, y):
        # last 3 bytes: positions 13,14,15 (0-indexed)
        b1, b2, b3 = xi[13], xi[14], xi[15]
        # order 1
        key1 = b3
        counts[1][key1][yi] += 1
        # order 2
        key2 = b2 | (b3 << 8)
        counts[2][key2][yi] += 1
        # order 3
        key3 = b1 | (b2 << 8) | (b3 << 16)
        counts[3][key3][yi] += 1

    # Determine most frequent class for each context (tie-break: smallest class)
    entries = {1: [], 2: [], 3: []}
    for order in (1,2,3):
        for key, cnt in counts[order].items():
            best = int(np.argmax(cnt))  # argmax returns first max
            entries[order].append((key, best))

    # Default class: overall most frequent
    total_counts = np.zeros(C, dtype=np.int32)
    for yi in y:
        total_counts[yi] += 1
    default_class = int(np.argmax(total_counts))

    # Build hash tables
    tables = {}
    for order in (1,2,3):
        keys = [k for k,_ in entries[order]]
        vals = [v for _,v in entries[order]]
        if keys:
            size, k_arr, v_arr = build_hash_table(np.array(keys, dtype=np.uint32),
                                                  np.array(vals, dtype=np.uint8))
        else:
            size = 1
            k_arr = np.array([0xFFFFFFFF], dtype=np.uint32)
            v_arr = np.array([0], dtype=np.uint8)
        tables[order] = (size, k_arr, v_arr)

    # Write weights.bin
    # Magic: 'NGM3' (0x334D474E little-endian)
    magic = 0x334D474E
    out = bytearray()
    out += struct.pack("<I", magic)
    out += struct.pack("<B", default_class)
    out += b"\x00\x00\x00"  # padding to 4-byte align? Not needed but keep alignment for readability
    for order in (1,2,3):
        size, k_arr, v_arr = tables[order]
        out += struct.pack("<I", size)
        out += k_arr.tobytes()
        out += v_arr.tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* 3-gram backoff model for next-character prediction.
 * ./infer weights.bin in.rec N
 * Input records: 16 bytes each. Output: one byte class per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* Hash table lookup with linear probing.
 * keys: array of uint32_t, size power of two. Empty slots = 0xFFFFFFFF.
 * Returns 1 if found, 0 otherwise. */
static int lookup(const uint32_t *keys, const uint8_t *vals, uint32_t size, uint32_t key, uint8_t *out) {
    uint32_t h = (key * 0x9E3779B1u) & (size - 1);
    while (1) {
        uint32_t k = keys[h];
        if (k == 0xFFFFFFFFu) return 0;
        if (k == key) { *out = vals[h]; return 1; }
        h = (h + 1) & (size - 1);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "weights too small\n"); return 3; }

    // Parse header
    uint32_t magic = w[0] | w[1] << 8 | w[2] << 16 | w[3] << 24;
    if (magic != 0x334D474Eu) { fprintf(stderr, "bad magic\n"); return 3; }
    uint8_t default_class = w[4];
    const unsigned char *ptr = w + 8; // after magic (4) + default (1) + padding (3)

    // Three tables: order 1,2,3
    uint32_t sizes[3];
    const uint32_t *keys[3];
    const uint8_t *vals[3];
    for (int o = 0; o < 3; o++) {
        if (ptr + 4 > w + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        sizes[o] = ptr[0] | ptr[1] << 8 | ptr[2] << 16 | ptr[3] << 24;
        ptr += 4;
        keys[o] = (const uint32_t *)ptr;
        ptr += sizes[o] * sizeof(uint32_t);
        vals[o] = ptr;
        ptr += sizes[o] * sizeof(uint8_t);
    }
    if (ptr != w + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        // last three bytes: indices 13,14,15
        uint8_t b1 = xi[13], b2 = xi[14], b3 = xi[15];
        uint8_t pred = default_class;
        // try order 3
        uint32_t key3 = b1 | (b2 << 8) | (b3 << 16);
        if (lookup(keys[2], vals[2], sizes[2], key3, &pred)) {
            put_rec(stdout, &pred, 1);
            continue;
        }
        // order 2
        uint32_t key2 = b2 | (b3 << 8);
        if (lookup(keys[1], vals[1], sizes[1], key2, &pred)) {
            put_rec(stdout, &pred, 1);
            continue;
        }
        // order 1
        uint32_t key1 = b3;
        if (lookup(keys[0], vals[0], sizes[0], key1, &pred)) {
            put_rec(stdout, &pred, 1);
            continue;
        }
        // default
        put_rec(stdout, &default_class, 1);
    }
    return 0;
}
```