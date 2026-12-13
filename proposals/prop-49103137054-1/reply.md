```hypothesis
Family: label-hashngram. A maxent (log-linear) model over hashed character n-gram features (orders 1–4 from the last 8 context bytes) with a 32768-bin weight table. The hash trick gives Kneser-Ney–like backoff via parameter sharing, while the linear structure keeps inference at ~26 table lookups per item. If dev accuracy ≤ 0.5157 (KN baseline) or Ir/item > 5000, the approach fails.
```
```python
import json, math, struct, sys
import numpy as np

D = 32768
MAX_ORDER = 4
CONTEXT_BYTES = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_byte_to_class(class_chars):
    mapping = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        mapping[ord(ch)] = idx
    return mapping

def hash_ngram(ngram, pos, order):
    h = 0x9e3779b9 ^ (pos * 1315423911) ^ (order * 2654435761)
    for c in ngram:
        h = (h * 131 + c) & 0xffffffff
    h ^= h >> 16
    h = (h * 0x85ebca6b) & 0xffffffff
    h ^= h >> 13
    h = (h * 0xc2b2ae35) & 0xffffffff
    h ^= h >> 16
    idx = h & (D - 1)
    sign = 1.0 if ((h >> 15) & 1) == 0 else -1.0
    return idx, sign

def extract_features(context_indices):
    ctx = context_indices[-CONTEXT_BYTES:]
    feats = []
    for order in range(1, MAX_ORDER + 1):
        for start in range(0, CONTEXT_BYTES - order + 1):
            ngram = ctx[start:start+order]
            idx, sign = hash_ngram(ngram, start, order)
            feats.append((idx, sign))
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]
    byte_to_class = build_byte_to_class(class_chars)

    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    assert n == len(y_recs)

    X = np.zeros((n, 16), dtype=np.uint8)
    for i, rec in enumerate(X_recs):
        assert len(rec) == 16
        X[i] = byte_to_class[np.frombuffer(rec, dtype=np.uint8)]
    y = np.array([byte_to_class[rec[0]] for rec in y_recs], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    W = (rng.normal(0, 0.01, (D, C))).astype(np.float32)
    m = np.zeros((D, C), dtype=np.float32)
    v = np.zeros((D, C), dtype=np.float32)
    t = 0

    all_features = [extract_features(X[i]) for i in range(n)]

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_size = len(idx)
            grad_W = np.zeros((D, C), dtype=np.float32)

            for b in range(batch_size):
                i = idx[b]
                feats = all_features[i]
                target = y[i]

                scores = np.zeros(C, dtype=np.float32)
                for f_idx, sign in feats:
                    scores += sign * W[f_idx]

                scores -= scores.max()
                exp_scores = np.exp(scores)
                probs = exp_scores / exp_scores.sum()

                grad = probs.astype(np.float32)
                grad[target] -= 1.0

                for f_idx, sign in feats:
                    grad_W[f_idx] += sign * grad

            grad_W /= batch_size
            grad_W += L2 * W

            t += 1
            m = 0.9 * m + 0.1 * grad_W
            v = 0.999 * v + 0.001 * grad_W * grad_W
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x484E4748
    header = struct.pack("<IIIBB", magic, D, C, MAX_ORDER, CONTEXT_BYTES)
    out = header + byte_to_class.tobytes() + W.astype("<f4").tobytes()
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

static uint32_t hash_ngram(const unsigned char *ngram, int len, int pos, int order) {
    uint32_t h = 0x9e3779b9u ^ (pos * 1315423911u) ^ (order * 2654435761u);
    for (int i = 0; i < len; i++) h = h * 131 + ngram[i];
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);

    if (nw < 270) { fprintf(stderr, "weights too small\n"); return 3; }
    if (wb[0]!=0x48 || wb[1]!=0x4E || wb[2]!=0x47 || wb[3]!=0x48) { fprintf(stderr, "bad magic\n"); return 3; }

    uint32_t D = *(uint32_t*)(wb+4);
    uint32_t C = *(uint32_t*)(wb+8);
    unsigned char max_order = wb[12];
    unsigned char context_bytes = wb[13];
    unsigned char *byte_to_class = wb + 14;
    float *W = (float*)(wb + 14 + 256);

    long expected = 270L + (long)D * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    if (C < 1 || C > 65 || max_order != 4 || context_bytes != 8) { fprintf(stderr, "bad header values\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        unsigned char ctx[8];
        for (int j = 0; j < 8; j++) ctx[j] = byte_to_class[xi[8 + j]];

        memset(scores, 0, C * sizeof(float));

        for (int order = 1; order <= 4; order++) {
            for (int start = 0; start <= 8 - order; start++) {
                uint32_t h = hash_ngram(ctx + start, order, start, order);
                uint32_t idx = h & (D - 1);
                float sign = (h & 0x8000) ? -1.0f : 1.0f;
                const float *wrow = W + (long)idx * C;
                for (uint32_t c = 0; c < C; c++) scores[c] += sign * wrow[c];
            }
        }

        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```