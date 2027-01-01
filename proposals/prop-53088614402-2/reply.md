```hypothesis
Family: label-ngrammlp - MLP on exact suffix n-gram counts (orders 1-6). Why: Kneser-Ney uses fixed discounting; an MLP learns optimal, context-sensitive interpolation from exact counts, avoiding hash collisions of hashngram. Fixed 16-byte context means only 6 suffix n-grams per item - tiny feature vector (6 floats) enables fast binary-search + MLP inference. Beats label-kn (0.5157) if neural smoothing adapts better to Shakespeare's morphology. Fails if dev accuracy < 0.51 (MLP overfits or counts insufficient).
```
```python
import json, math, struct, sys, bisect
import numpy as np

MAX_ORDER, HIDDEN, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 6, 64, 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def pack_ngram(classes, start, length):
    """Pack length class indices (0-63) from classes[start:start+length] into uint64, most recent in low bits."""
    key = 0
    for idx in classes[start:start+length]:
        key = (key << 6) | idx
    return key

def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    byte_to_class = np.full(256, 255, dtype=np.uint8)
    for ci, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = ci

    ctx_recs = records(sys.argv[2])
    tgt_recs = records(sys.argv[3])
    n = len(ctx_recs)
    assert all(len(c) == 16 for c in ctx_recs)
    assert all(len(t) == 1 for t in tgt_recs)

    X = np.zeros((n, 16), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    for i, (c, t) in enumerate(zip(ctx_recs, tgt_recs)):
        X[i] = byte_to_class[np.frombuffer(c, dtype=np.uint8)]
        y[i] = byte_to_class[t[0]]

    split = n - n // 5  # last 20% for tuning
    X_tr, X_tu = X[:split], X[split:]
    y_tr, y_tu = y[:split], y[split:]

    # Build count tables from training portion
    counts = [{} for _ in range(MAX_ORDER)]
    for row in X_tr:
        for k in range(1, MAX_ORDER + 1):
            key = pack_ngram(row, 16 - k, k)
            counts[k-1][key] = counts[k-1].get(key, 0) + 1

    def featurize(X_rows, count_tables):
        m = X_rows.shape[0]
        feat = np.zeros((m, MAX_ORDER), dtype=np.float32)
        for i, row in enumerate(X_rows):
            for k in range(1, MAX_ORDER + 1):
                key = pack_ngram(row, 16 - k, k)
                c = count_tables[k-1].get(key, 0)
                feat[i, k-1] = math.log(c + 1.0)
        return feat

    Z_tr = featurize(X_tr, counts)
    Z_tu = featurize(X_tu, counts)

    # Train MLP on tuning split to validate (fixed arch, so just train final on all)
    # Rebuild counts on all data
    counts_all = [{} for _ in range(MAX_ORDER)]
    for row in X:
        for k in range(1, MAX_ORDER + 1):
            key = pack_ngram(row, 16 - k, k)
            counts_all[k-1][key] = counts_all[k-1].get(key, 0) + 1
    Z_all = featurize(X, counts_all)

    rng = np.random.default_rng(SEED)
    in_dim = MAX_ORDER
    C = card["classes"]
    W1 = (rng.uniform(-1, 1, (in_dim, HIDDEN)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_all[idx], y[idx]
            h = np.maximum(z @ W1 + b1, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (h > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights.bin
    # Magic, MAX_ORDER, HIDDEN, C
    out = struct.pack("<4i", 0x4E474D4C, MAX_ORDER, HIDDEN, C)  # 'NGML'
    # byte_to_class[256]
    out += byte_to_class.astype(np.uint8).tobytes()
    # For each order: num_ngrams (i4), keys (u8[]), counts (u4[])
    for k in range(MAX_ORDER):
        items = sorted(counts_all[k].items())
        keys = np.array([kv[0] for kv in items], dtype=np.uint64)
        cnts = np.array([kv[1] for kv in items], dtype=np.uint32)
        out += struct.pack("<i", len(items))
        out += keys.astype("<u8").tobytes()
        out += cnts.astype("<u4").tobytes()
    # MLP weights
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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

static uint32_t binsearch_cnt(const uint64_t *keys, const uint32_t *cnts, uint32_t n, uint64_t key) {
    uint32_t lo = 0, hi = n;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (keys[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return (lo < n && keys[lo] == key) ? cnts[lo] : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x4E474D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int MAX_ORDER = hd[1], HIDDEN = hd[2], C = hd[3];
    if (MAX_ORDER != 6 || C != 65 || HIDDEN != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }

    unsigned char *p = wb + 16;
    uint8_t byte_to_class[256];
    memcpy(byte_to_class, p, 256); p += 256;

    uint64_t **ord_keys = malloc(MAX_ORDER * sizeof(uint64_t*));
    uint32_t **ord_cnts = malloc(MAX_ORDER * sizeof(uint32_t*));
    uint32_t *ord_lens = malloc(MAX_ORDER * sizeof(uint32_t));
    for (int k = 0; k < MAX_ORDER; k++) {
        uint32_t len = *(uint32_t*)p; p += 4;
        ord_lens[k] = len;
        ord_keys[k] = (uint64_t*)p; p += len * 8;
        ord_cnts[k] = (uint32_t*)p; p += len * 4;
    }
    float *W1 = (float*)p; p += 6 * HIDDEN * 4;
    float *b1 = (float*)p; p += HIDDEN * 4;
    float *W2 = (float*)p; p += HIDDEN * C * 4;
    float *b2 = (float*)p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[6], hidden[64], scores[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        uint8_t cls[16];
        for (int j = 0; j < 16; j++) cls[j] = byte_to_class[xi[j]];

        for (int ord = 0; ord < MAX_ORDER; ord++) {
            uint64_t key = 0;
            for (int j = 15 - ord; j < 16; j++) key = (key << 6) | cls[j];
            uint32_t cnt = binsearch_cnt(ord_keys[ord], ord_cnts[ord], ord_lens[ord], key);
            feat[ord] = logf((float)cnt + 1.0f);
        }

        for (int h = 0; h < HIDDEN; h++) {
            float sum = b1[h];
            for (int f = 0; f < 6; f++) sum += feat[f] * W1[f * HIDDEN + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < HIDDEN; h++) sum += hidden[h] * W2[h * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```