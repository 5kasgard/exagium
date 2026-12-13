```hypothesis
Family: label-suffixgate (Gated Suffix N-gram).
Kneser-Ney uses fixed interpolation weights across n-gram orders; this model learns context-dependent weights via a tiny 1-hidden-layer net (32 units) over the full 16-byte context, combining suffix n-grams of orders 1–5 with add-k smoothing.
The gating net adapts to local context (e.g., prefers longer suffixes in predictable patterns, shorter in noisy ones), which fixed smoothing cannot.
If dev accuracy ≤ 0.5157, context-gating adds no value over Kneser-Ney's principled smoothing.
```
```python
import json, math, struct, sys
import numpy as np

MAX_ORDER = 5
H = 32
SMOOTHING = 0.1
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 256
EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def pack_key(suffix):
    return int.from_bytes(suffix, 'little')

def build_ngrams(X, y, max_order):
    ngrams = [{} for _ in range(max_order)]
    for i in range(len(X)):
        ctx = X[i]
        target = y[i]
        for n in range(1, max_order + 1):
            suffix = ctx[16 - n:16]
            key = pack_key(suffix)
            if key not in ngrams[n - 1]:
                ngrams[n - 1][key] = np.zeros(65, dtype=np.uint32)
            ngrams[n - 1][key][target] += 1
    tables = []
    for n in range(max_order):
        items = sorted(ngrams[n].items())
        keys = np.array([k for k, _ in items], dtype=np.uint64)
        counts = np.stack([c for _, c in items], axis=0)
        tables.append((keys, counts))
    return tables

def get_ngram_probs(tables, ctx, max_order, smoothing):
    probs = np.zeros((max_order, 65), dtype=np.float32)
    for n in range(1, max_order + 1):
        suffix = ctx[16 - n:16]
        key = pack_key(suffix)
        keys, counts = tables[n - 1]
        idx = np.searchsorted(keys, key)
        if idx < len(keys) and keys[idx] == key:
            c = counts[idx].astype(np.float32)
        else:
            c = np.zeros(65, dtype=np.float32)
        c += smoothing
        probs[n - 1] = c / c.sum()
    return probs

def encode_context(ctx):
    vec = np.zeros(16 * 256, dtype=np.float32)
    for j, b in enumerate(ctx):
        vec[j * 256 + b] = 1.0
    return vec

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 65
    d = card["input"]["bytes"]
    assert d == 16

    rng = np.random.default_rng(SEED)

    tables = build_ngrams(X, y, MAX_ORDER)

    W1 = (rng.uniform(-1, 1, (4096, H)) * math.sqrt(6.0 / 4096)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, MAX_ORDER)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(MAX_ORDER, np.float32)

    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    ngram_probs_all = np.zeros((len(X), MAX_ORDER, 65), dtype=np.float32)
    for i in range(len(X)):
        ngram_probs_all[i] = get_ngram_probs(tables, X[i], MAX_ORDER, SMOOTHING)

    for epoch in range(EPOCHS):
        order = rng.permutation(len(X))
        for s in range(0, len(X), BATCH):
            idx = order[s:s + BATCH]
            batch_x = X[idx]
            batch_y = y[idx]
            batch_ngram_probs = ngram_probs_all[idx]

            B = len(idx)
            enc = np.zeros((B, 4096), dtype=np.float32)
            for b in range(B):
                enc[b] = encode_context(batch_x[b])
            h = enc @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            w = np.exp(logits)
            w /= w.sum(axis=1, keepdims=True)

            p = np.einsum('bo,boe->be', w, batch_ngram_probs)

            grad_p = p.copy()
            grad_p[np.arange(B), batch_y] -= 1.0
            grad_p /= B

            grad_w = np.einsum('be,boe->bo', grad_p, batch_ngram_probs)
            grad_logits = w * (grad_w - (grad_w * w).sum(axis=1, keepdims=True))

            grad_W2 = h_relu.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = enc.T @ grad_h
            grad_b1 = grad_h.sum(axis=0)

            grad_W1 += L2 * W1
            grad_W2 += L2 * W2

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p_arr, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p_arr -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = bytearray()
    out += struct.pack("<5if", 0x47534E47, d, H, C, MAX_ORDER, SMOOTHING)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    for n in range(MAX_ORDER):
        keys, counts = tables[n]
        out += struct.pack("<I", len(keys))
        out += keys.astype("<Q").tobytes()
        out += counts.astype("<I").tobytes()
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

static int bsearch_u64(const uint64_t *arr, int n, uint64_t key) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (arr[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    return (lo < n && arr[lo] == key) ? lo : -1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }

    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x47534E47) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    int d = hd[1], H = hd[2], C = hd[3], MAX_ORDER = hd[4];
    float smoothing = *(float*)(wb + 20);
    if (d != 16 || C != 65 || MAX_ORDER > 8 || H > 128) { fprintf(stderr, "bad weights: params\n"); return 3; }

    float *ptr = (float*)(wb + 24);
    float *W1 = ptr; ptr += 4096 * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += H * MAX_ORDER;
    float *b2 = ptr; ptr += MAX_ORDER;

    struct NGramTable {
        int n;
        int num_entries;
        uint64_t *keys;
        uint32_t *counts;
    } tables[8];

    unsigned char *table_ptr = (unsigned char*)ptr;
    for (int o = 0; o < MAX_ORDER; o++) {
        if (table_ptr + 4 > wb + nw) { fprintf(stderr, "truncated weights\n"); return 3; }
        uint32_t num = *(uint32_t*)table_ptr; table_ptr += 4;
        tables[o].n = o + 1;
        tables[o].num_entries = num;
        tables[o].keys = (uint64_t*)table_ptr; table_ptr += num * 8;
        tables[o].counts = (uint32_t*)table_ptr; table_ptr += num * 65 * 4;
    }
    if (table_ptr != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * MAX_ORDER);
    float *w = malloc(sizeof(float) * MAX_ORDER);
    float *p = malloc(sizeof(float) * 65);
    float *ngram_probs = malloc(sizeof(float) * MAX_ORDER * 65);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < H; j++) h[j] = b1[j];
        for (int j = 0; j < d; j++) {
            int b = xi[j];
            const float *w1_col = W1 + (j * 256 + b) * H;
            for (int u = 0; u < H; u++) h[u] += w1_col[u];
        }
        for (int u = 0; u < H; u++) if (h[u] < 0) h[u] = 0;

        for (int o = 0; o < MAX_ORDER; o++) {
            logits[o] = b2[o];
            for (int u = 0; u < H; u++) logits[o] += h[u] * W2[u * MAX_ORDER + o];
        }
        float max_logit = logits[0];
        for (int o = 1; o < MAX_ORDER; o++) if (logits[o] > max_logit) max_logit = logits[o];
        float sum_exp = 0;
        for (int o = 0; o < MAX_ORDER; o++) {
            w[o] = expf(logits[o] - max_logit);
            sum_exp += w[o];
        }
        for (int o = 0; o < MAX_ORDER; o++) w[o] /= sum_exp;

        for (int o = 0; o < MAX_ORDER; o++) {
            int n = o + 1;
            uint64_t key = 0;
            for (int j = 0; j < n; j++) {
                key |= (uint64_t)xi[d - n + j] << (8 * j);
            }
            int idx = bsearch_u64(tables[o].keys, tables[o].num_entries, key);
            float *prob = ngram_probs + o * 65;
            if (idx >= 0) {
                const uint32_t *counts = tables[o].counts + idx * 65;
                float sum = 65.0f * smoothing;
                for (int c = 0; c < 65; c++) sum += counts[c];
                for (int c = 0; c < 65; c++) prob[c] = (counts[c] + smoothing) / sum;
            } else {
                for (int c = 0; c < 65; c++) prob[c] = 1.0f / 65.0f;
            }
        }

        for (int c = 0; c < 65; c++) {
            float val = 0;
            for (int o = 0; o < MAX_ORDER; o++) val += w[o] * ngram_probs[o * 65 + c];
            p[c] = val;
        }

        unsigned char best = 0;
        for (int c = 1; c < 65; c++) if (p[c] > p[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```