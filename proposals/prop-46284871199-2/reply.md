```hypothesis
We propose "label-ngram3": a backoff n-gram model using the last 3, 2, and 1 bytes of the 16‑byte context.
It stores the most frequent next character for each n‑gram in compact open‑addressing hash tables.
Character‑level n‑grams are strong baselines for text prediction and should beat the linear model
which treats each position independently. If it does not beat label‑linear, it shows that
longer‑range context (beyond 3 bytes) is essential for this task.
```
```python
"""label-ngram3: backoff n-gram model (3,2,1-grams) for next-character prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, struct, sys
import numpy as np

# Fixed hash table sizes (powers of two)
SIZE3 = 65536   # 2^16
SIZE2 = 8192    # 2^13
SIZE1 = 256     # 2^8
EMPTY3 = 0xFFFFFFFF
EMPTY2 = 0xFFFF
EMPTY1 = 0xFF
MAGIC = 0x4E475233  # "NGR3"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_table(keys, classes, size, empty_sentinel):
    """keys: list of int keys, classes: list of uint8 class for each key (same order).
    Returns (key_array, class_array) of length size."""
    key_arr = np.full(size, empty_sentinel, dtype=np.uint32)
    cls_arr = np.zeros(size, dtype=np.uint8)
    for key, cls in zip(keys, classes):
        idx = key & (size - 1)
        while key_arr[idx] != empty_sentinel:
            idx = (idx + 1) & (size - 1)
        key_arr[idx] = key
        cls_arr[idx] = cls
    return key_arr, cls_arr

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 16
    C = card["classes"]         # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    n = X.shape[0]

    # Count frequencies for each n-gram
    from collections import defaultdict
    cnt3 = defaultdict(lambda: np.zeros(C, dtype=np.int32))
    cnt2 = defaultdict(lambda: np.zeros(C, dtype=np.int32))
    cnt1 = defaultdict(lambda: np.zeros(C, dtype=np.int32))

    for i in range(n):
        ctx = X[i]
        target = y[i]
        # last 3 bytes
        k3 = (ctx[13] << 16) | (ctx[14] << 8) | ctx[15]
        cnt3[k3][target] += 1
        # last 2 bytes
        k2 = (ctx[14] << 8) | ctx[15]
        cnt2[k2][target] += 1
        # last 1 byte
        k1 = ctx[15]
        cnt1[k1][target] += 1

    # Determine majority class per n-gram (ties broken by smallest class index)
    def majority_items(cnt_dict):
        keys, classes = [], []
        for key in sorted(cnt_dict.keys()):
            arr = cnt_dict[key]
            best = int(np.argmax(arr))
            keys.append(key)
            classes.append(best)
        return keys, classes

    keys3, cls3 = majority_items(cnt3)
    keys2, cls2 = majority_items(cnt2)
    keys1, cls1 = majority_items(cnt1)

    # Global majority
    global_counts = np.bincount(y, minlength=C)
    global_maj = int(np.argmax(global_counts))

    # Build hash tables
    key_arr3, cls_arr3 = build_table(keys3, cls3, SIZE3, EMPTY3)
    key_arr2, cls_arr2 = build_table(keys2, cls2, SIZE2, EMPTY2)
    key_arr1, cls_arr1 = build_table(keys1, cls1, SIZE1, EMPTY1)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        # Header: magic, size3, size2, size1, majority, padding(3)
        f.write(struct.pack("<IIIIB3x", MAGIC, SIZE3, SIZE2, SIZE1, global_maj))
        # Tables: keys (uint32) then classes (uint8)
        f.write(key_arr3.astype("<u4").tobytes())
        f.write(cls_arr3.astype("<u1").tobytes())
        f.write(key_arr2.astype("<u4").tobytes())
        f.write(cls_arr2.astype("<u1").tobytes())
        f.write(key_arr1.astype("<u4").tobytes())
        f.write(cls_arr1.astype("<u1").tobytes())

if __name__ == "__main__":
    main()
```
```c
/* label-ngram3 inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte class index. */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* Linear probing lookup in a table with power-of-two size.
 * keys: uint32_t array of length size, empty sentinel = empty_key.
 * vals: uint8_t array of length size.
 * Returns 1 if found and sets *out_val, else 0. */
static int lookup(const uint32_t *keys, const uint8_t *vals, uint32_t size, uint32_t key, uint32_t empty_key, uint8_t *out_val) {
    uint32_t mask = size - 1;
    uint32_t idx = key & mask;
    while (keys[idx] != empty_key) {
        if (keys[idx] == key) {
            *out_val = vals[idx];
            return 1;
        }
        idx = (idx + 1) & mask;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    /* Parse header */
    const uint32_t *hdr = (const uint32_t *)wbuf;
    uint32_t magic = hdr[0];
    if (magic != 0x4E475233) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t size3 = hdr[1], size2 = hdr[2], size1 = hdr[3];
    uint8_t majority = wbuf[16];  // after 4*4 = 16 bytes
    const uint8_t *ptr = wbuf + 20;  // 16 header + 1 majority + 3 padding = 20

    /* Expected sizes */
    long expected = 20
        + (long)size3 * (4 + 1)
        + (long)size2 * (4 + 1)
        + (long)size1 * (4 + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const uint32_t *keys3 = (const uint32_t *)ptr; ptr += size3 * 4;
    const uint8_t *vals3 = (const uint8_t *)ptr; ptr += size3;
    const uint32_t *keys2 = (const uint32_t *)ptr; ptr += size2 * 4;
    const uint8_t *vals2 = (const uint8_t *)ptr; ptr += size2;
    const uint32_t *keys1 = (const uint32_t *)ptr; ptr += size1 * 4;
    const uint8_t *vals1 = (const uint8_t *)ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        uint32_t key3 = (xi[13] << 16) | (xi[14] << 8) | xi[15];
        uint32_t key2 = (xi[14] << 8) | xi[15];
        uint32_t key1 = xi[15];
        uint8_t pred;
        if (lookup(keys3, vals3, size3, key3, 0xFFFFFFFF, &pred)) {
            put_rec(stdout, &pred, 1);
        } else if (lookup(keys2, vals2, size2, key2, 0xFFFF, &pred)) {
            put_rec(stdout, &pred, 1);
        } else if (lookup(keys1, vals1, size1, key1, 0xFF, &pred)) {
            put_rec(stdout, &pred, 1);
        } else {
            put_rec(stdout, &majority, 1);
        }
    }
    return 0;
}
```