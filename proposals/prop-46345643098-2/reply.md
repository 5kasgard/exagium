```hypothesis
Family: label-ngram. A count-based n-gram language model with linear interpolation of orders 1–4 (plus uniform order 0). Interpolation weights are tuned by EM on the held-out 20% tuning split, then the model is retrained on all data. At inference, each order contributes a probability distribution from its suffix-count table; the mixture is combined with the tuned lambdas and the argmax class is emitted. This captures local sequential dependencies that per-position one-hot models miss, while remaining extremely fast (binary search in small sorted tables) and deterministic. If dev accuracy does not exceed label-linear (0.3375) or inference cost is not lower, the approach fails.
```

```python
"""label-ngram: count-based n-gram model with linear interpolation for next-byte prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, struct, sys, math
import numpy as np

MAX_ORDER = 4       # maximum n-gram order (suffix length)
EM_ITER = 20        # EM iterations for interpolation weights
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def pack_ngram(bytes_seq):
    """Pack a sequence of bytes (oldest first) into a uint64."""
    key = 0
    for b in bytes_seq:
        key = (key << 8) | b
    return key

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X_raw = records(sys.argv[2])        # list of 16-byte contexts
    y_raw = records(sys.argv[3])        # list of 1-byte labels
    n = len(X_raw)
    assert len(y_raw) == n

    # Convert to numpy arrays
    X = np.frombuffer(b"".join(X_raw), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_raw], dtype=np.int64)

    # Split: last 20% for tuning (file order)
    tune_start = int(0.8 * n)
    X_train, X_tune = X[:tune_start], X[tune_start:]
    y_train, y_tune = y[:tune_start], y[tune_start:]

    # Build count tables on training part for each order
    # counts[k] is dict: key -> array of C uint32 counts
    counts = [{} for _ in range(MAX_ORDER + 1)]  # index by order, 0 unused
    for i in range(len(X_train)):
        ctx = X_train[i]
        target = y_train[i]
        for k in range(1, MAX_ORDER + 1):
            ngram = ctx[d - k:]                 # last k bytes
            key = pack_ngram(ngram)
            arr = counts[k].get(key)
            if arr is None:
                arr = np.zeros(C, dtype=np.uint32)
                counts[k][key] = arr
            arr[target] += 1

    # Precompute total counts per n-gram for each order
    totals = [{} for _ in range(MAX_ORDER + 1)]
    for k in range(1, MAX_ORDER + 1):
        for key, arr in counts[k].items():
            totals[k][key] = arr.sum()

    # EM to estimate interpolation weights lambda_0..lambda_MAX_ORDER on tuning set
    lambdas = np.ones(MAX_ORDER + 1, dtype=np.float64) / (MAX_ORDER + 1)
    for _ in range(EM_ITER):
        # Accumulate expected counts for each order
        lambda_num = np.zeros(MAX_ORDER + 1, dtype=np.float64)
        for i in range(len(X_tune)):
            ctx = X_tune[i]
            target = y_tune[i]
            # Compute probability from each order
            probs = np.zeros(MAX_ORDER + 1, dtype=np.float64)
            # Order 0: uniform
            probs[0] = 1.0 / C
            for k in range(1, MAX_ORDER + 1):
                ngram = ctx[d - k:]
                key = pack_ngram(ngram)
                if key in counts[k]:
                    probs[k] = counts[k][key][target] / totals[k][key]
                else:
                    probs[k] = 0.0
            # Mixture probability for the true class
            mix = np.dot(lambdas, probs)
            if mix > 0:
                # Posterior responsibility
                resp = lambdas * probs / mix
                lambda_num += resp
        # M-step
        lambdas = lambda_num / lambda_num.sum()

    # Rebuild counts on ALL data with the final lambdas
    counts = [{} for _ in range(MAX_ORDER + 1)]
    for i in range(n):
        ctx = X[i]
        target = y[i]
        for k in range(1, MAX_ORDER + 1):
            ngram = ctx[d - k:]
            key = pack_ngram(ngram)
            arr = counts[k].get(key)
            if arr is None:
                arr = np.zeros(C, dtype=np.uint32)
                counts[k][key] = arr
            arr[target] += 1
    totals = [{} for _ in range(MAX_ORDER + 1)]
    for k in range(1, MAX_ORDER + 1):
        for key, arr in counts[k].items():
            totals[k][key] = arr.sum()

    # Prepare sorted entries for each order
    entries = []
    for k in range(1, MAX_ORDER + 1):
        items = sorted(counts[k].items())  # sort by key
        entries.append(items)

    # Write weights.bin
    # Header: magic, d, max_order, C, lambdas[0..max_order] (float32)
    # Then for each order k=1..max_order:
    #   int32 num_entries
    #   for each entry: uint64 key, uint16 total, uint16 counts[C]
    magic = 0x4E47524D  # 'NGRM'
    out = bytearray()
    out += struct.pack("<4i", magic, d, MAX_ORDER, C)
    out += np.array(lambdas, dtype=np.float32).tobytes()
    for k in range(1, MAX_ORDER + 1):
        items = entries[k-1]
        out += struct.pack("<i", len(items))
        for key, arr in items:
            total = totals[k][key]
            out += struct.pack("<QH", key, total)
            # counts as uint16 (max 24000 fits)
            out += arr.astype(np.uint16).tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-ngram inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte class index (0..64). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* Binary search in a sorted array of uint64_t keys. Returns index or -1. */
static int bsearch_u64(const uint64_t *keys, int n, uint64_t key) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (keys[mid] == key) return mid;
        if (keys[mid] < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;

    const uint32_t *hdr = (const uint32_t *)wb;
    if (nw < 16 || hdr[0] != 0x4E47524D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hdr[1], max_order = hdr[2], C = hdr[3];
    if (d != 16 || C != 65 || max_order != 4) { fprintf(stderr, "bad header\n"); return 3; }

    const float *lambdas = (const float *)(hdr + 4);
    const unsigned char *p = wb + 16 + (max_order + 1) * 4;

    /* Allocate per-order tables */
    uint64_t **keys = malloc((max_order + 1) * sizeof(uint64_t *));
    uint16_t **totals = malloc((max_order + 1) * sizeof(uint16_t *));
    uint16_t **counts = malloc((max_order + 1) * sizeof(uint16_t *));
    int *num_entries = malloc((max_order + 1) * sizeof(int));

    for (int k = 1; k <= max_order; k++) {
        int nent = *(const int32_t *)p; p += 4;
        num_entries[k] = nent;
        keys[k] = malloc(nent * sizeof(uint64_t));
        totals[k] = malloc(nent * sizeof(uint16_t));
        counts[k] = malloc(nent * C * sizeof(uint16_t));
        for (int i = 0; i < nent; i++) {
            keys[k][i] = *(const uint64_t *)p; p += 8;
            totals[k][i] = *(const uint16_t *)p; p += 2;
            memcpy(&counts[k][i * C], p, C * sizeof(uint16_t));
            p += C * sizeof(uint16_t);
        }
    }
    if (p - wb != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Initialize with uniform (order 0) */
        for (int c = 0; c < C; c++) scores[c] = lambdas[0] / C;

        /* For each order, find suffix and add interpolated probability */
        for (int ord = 1; ord <= max_order; ord++) {
            /* Pack last 'ord' bytes of context (xi[d-ord] .. xi[d-1]) */
            uint64_t key = 0;
            for (int j = d - ord; j < d; j++) key = (key << 8) | xi[j];
            int idx = bsearch_u64(keys[ord], num_entries[ord], key);
            if (idx >= 0) {
                uint16_t total = totals[ord][idx];
                const uint16_t *cnt = &counts[ord][idx * C];
                float lam = lambdas[ord];
                for (int c = 0; c < C; c++) {
                    scores[c] += lam * (cnt[c] / (float)total);
                }
            }
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```