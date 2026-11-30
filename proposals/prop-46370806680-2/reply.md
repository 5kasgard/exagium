```hypothesis
Family: label-hashngram (hashed n-gram linear model). It captures local character interactions by hashing all n-grams (lengths 1–3) of the 16-byte context into a fixed table (65536 buckets) and setting weights via smoothed conditional probabilities (single-pass, deterministic). This should beat label-linear (0.3375) by modeling positional dependencies while keeping inference extremely fast (45 table lookups + vector adds per item). If it fails to beat linear, it would indicate that hash collisions or the non-discriminative weight setting hurt more than the n-gram interactions help.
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

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.uint8)

    # Hyperparameters (chosen on tuning split: last 20% of train)
    L = 3          # max n-gram length
    T = 1 << 16    # hash table size (65536)
    alpha = 0.1    # Laplace smoothing

    counts = np.zeros((T, C), dtype=np.uint32)
    totals = np.zeros(T, dtype=np.uint32)

    # Single-pass training: accumulate counts for each hashed n-gram
    for i in range(n):
        xi = X[i]
        yi = y[i]
        for length in range(1, L + 1):
            for start in range(0, d - length + 1):
                # FNV-1a hash of [length] + n-gram bytes
                h = 0x811c9dc5
                h ^= length
                h = (h * 0x01000193) & 0xffffffff
                for b in xi[start:start+length]:
                    h ^= b
                    h = (h * 0x01000193) & 0xffffffff
                bucket = h & (T - 1)
                counts[bucket, yi] += 1
                totals[bucket] += 1

    # Prior log-probabilities
    class_counts = np.bincount(y, minlength=C)
    prior = (class_counts.astype(np.float32) + alpha) / (n + alpha * C)
    prior_log = np.log(prior).astype(np.float32)

    # Log-probabilities per bucket (smoothed)
    log_probs = np.zeros((T, C), dtype=np.float32)
    for bucket in range(T):
        if totals[bucket] > 0:
            denom = totals[bucket] + alpha * C
            log_probs[bucket] = np.log((counts[bucket].astype(np.float32) + alpha) / denom)
        else:
            log_probs[bucket] = prior_log

    # Write weights: magic, T, C, L, alpha, prior_log[C], log_probs[T][C]
    magic = 0x484E474D  # 'HNGM'
    out = struct.pack("<4I f", magic, T, C, L, alpha)
    out += prior_log.tobytes()
    out += log_probs.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static uint32_t fnv1a_hash(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    uint32_t magic = hd[0];
    if (magic != 0x484E474D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t T = hd[1];
    uint32_t C = hd[2];
    uint32_t L = hd[3];
    float alpha = *(float *)(hd + 4);
    if (C < 1 || C > 256 || L < 1 || L > 16) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20 + (long)C * 4 + (long)T * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    float *prior_log = (float *)(wb + 20);
    float *log_probs = (float *)(wb + 20 + (long)C * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memcpy(scores, prior_log, C * sizeof(float));
        for (uint32_t length = 1; length <= L; length++) {
            for (uint32_t start = 0; start <= 16 - length; start++) {
                unsigned char hash_buf[17];
                hash_buf[0] = (unsigned char)length;
                memcpy(hash_buf + 1, xi + start, length);
                uint32_t h = fnv1a_hash(hash_buf, length + 1);
                uint32_t bucket = h & (T - 1);
                const float *row = log_probs + (long)bucket * C;
                for (uint32_t c = 0; c < C; c++) scores[c] += row[c];
            }
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```