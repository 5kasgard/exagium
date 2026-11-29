```hypothesis
Family: label-hashnb (hashed n-gram Naive Bayes).
Why: Character prediction is driven by short suffix statistics; hashing maps variable-length suffixes (1-5 chars) to a fixed table, and summing log-probabilities implements a fast Naive Bayes combination that captures multi-character interactions missing in linear models.
Failure: If optimal context requires longer-range dependencies or position-specific patterns beyond 5-grams, accuracy will not exceed label-linear (0.3375).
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

def fnv1a_32(buf):
    h = 0x811c9dc5
    for b in buf:
        h ^= b
        h = (h * 0x01000193) & 0xffffffff
    return h

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    split = n - n // 5  # last 20% for tuning
    X_tr, X_tu = X[:split], X[split:]
    y_tr, y_tu = y[:split], y[split:]

    best_acc = -1.0
    best_cfg = None
    best_bias = None
    best_table = None

    for hash_size in (16384, 32768, 65536):
        for max_ngram in (3, 4, 5):
            for alpha in (0.1, 0.5, 1.0, 2.0):
                table = np.zeros((hash_size, C), dtype=np.float64)
                bias_cnt = np.zeros(C, dtype=np.float64)
                for i in range(len(X_tr)):
                    ctx = X_tr[i]
                    tgt = y_tr[i]
                    bias_cnt[tgt] += 1
                    for L in range(1, max_ngram + 1):
                        if L > 16: break
                        suffix = ctx[16 - L:16]
                        h = fnv1a_32(bytes([L]) + suffix.tobytes())
                        idx = h % hash_size
                        table[idx, tgt] += 1
                bias_tot = bias_cnt.sum()
                bias = np.log((bias_cnt + alpha) / (bias_tot + alpha * C))
                row_tot = table.sum(axis=1, keepdims=True)
                table = np.log((table + alpha) / (row_tot + alpha * C))

                correct = 0
                for i in range(len(X_tu)):
                    ctx = X_tu[i]
                    tgt = y_tu[i]
                    scores = bias.copy()
                    for L in range(1, max_ngram + 1):
                        if L > 16: break
                        suffix = ctx[16 - L:16]
                        h = fnv1a_32(bytes([L]) + suffix.tobytes())
                        idx = h % hash_size
                        scores += table[idx]
                    if scores.argmax() == tgt:
                        correct += 1
                acc = correct / len(X_tu)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (hash_size, max_ngram, alpha)
                    best_bias = bias.astype(np.float32)
                    best_table = table.astype(np.float32)
                    print(f"  new best: hash={hash_size}, ngram={max_ngram}, alpha={alpha}, acc={acc:.4f}")

    print(f"Best config: {best_cfg}, acc={best_acc:.4f}")
    hash_size, max_ngram, alpha = best_cfg
    table = np.zeros((hash_size, C), dtype=np.float64)
    bias_cnt = np.zeros(C, dtype=np.float64)
    for i in range(n):
        ctx = X[i]
        tgt = y[i]
        bias_cnt[tgt] += 1
        for L in range(1, max_ngram + 1):
            if L > 16: break
            suffix = ctx[16 - L:16]
            h = fnv1a_32(bytes([L]) + suffix.tobytes())
            idx = h % hash_size
            table[idx, tgt] += 1
    bias_tot = bias_cnt.sum()
    bias = np.log((bias_cnt + alpha) / (bias_tot + alpha * C))
    row_tot = table.sum(axis=1, keepdims=True)
    table = np.log((table + alpha) / (row_tot + alpha * C))
    best_bias = bias.astype(np.float32)
    best_table = table.astype(np.float32)

    magic = 0x484E4231  # "HNB1"
    out = struct.pack("<4I", magic, hash_size, max_ngram, C)
    out += best_bias.tobytes()
    out += best_table.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static uint32_t fnv1a(const unsigned char *data, int len) {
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x484E4231) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t hash_size = hd[1];
    uint32_t max_ngram = hd[2];
    uint32_t C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16 + (long)C * 4 + (long)hash_size * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *table = bias + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    unsigned char tmp[17];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memcpy(scores, bias, C * sizeof(float));
        for (uint32_t L = 1; L <= max_ngram && L <= 16; L++) {
            tmp[0] = (unsigned char)L;
            memcpy(tmp + 1, xi + 16 - L, L);
            uint32_t h = fnv1a(tmp, L + 1);
            uint32_t idx = h % hash_size;
            const float *row = table + (long)idx * C;
            for (uint32_t c = 0; c < C; c++) scores[c] += row[c];
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```