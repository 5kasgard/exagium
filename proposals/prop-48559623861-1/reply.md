```hypothesis
Family label-hashngram: a linear model over hashed character n-grams (1–4) from the 16-byte context.
The 16-byte context yields 58 n-grams; each is hashed into a fixed table (2^18 rows × 65 classes) with FNV-1a.
Training uses Adam on cross-entropy; inference sums the 58 row-vectors and adds bias.
This captures the same local statistics as Kneser-Ney but with learned, context-independent weights
and no backoff machinery. Expect dev accuracy > 0.52 with ~20k Ir/item (hash + 58×65 adds).
Failure: if dev accuracy ≤ 0.5157 or Ir/item > 100k.
```
```python
import json, math, struct, sys

import numpy as np

TABLE_BITS = 18
TABLE_SIZE = 1 << TABLE_BITS
MAX_NGRAM = 4
SEED, LR, BATCH, EPOCHS = 1, 0.01, 256, 5

FNV_OFFSET = 0x811c9dc5
FNV_PRIME = 0x01000193

def fnv1a_32(buf: bytes) -> int:
    h = FNV_OFFSET
    for b in buf:
        h ^= b
        h = (h * FNV_PRIME) & 0xffffffff
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def ngram_hashes(ctx: bytes):
    """Return list of hash indices for all n-grams (1..MAX_NGRAM) in ctx."""
    L = len(ctx)
    hashes = []
    for n in range(1, MAX_NGRAM + 1):
        for i in range(L - n + 1):
            h = fnv1a_32(ctx[i:i+n])
            hashes.append(h & (TABLE_SIZE - 1))
    return hashes

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    ctx_len = card["input"]["bytes"]
    assert ctx_len == 16

    train_ctx = records(sys.argv[2])
    train_tgt = [r[0] for r in records(sys.argv[3])]
    n = len(train_ctx)

    # weights: table[TABLE_SIZE, C] + bias[C]
    rng = np.random.default_rng(SEED)
    table = rng.normal(0, 0.01, (TABLE_SIZE, C)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    mt, vt = np.zeros_like(table), np.zeros_like(table)
    mb, vb = np.zeros_like(bias), np.zeros_like(bias)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    idx = np.arange(n)
    for ep in range(EPOCHS):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s+BATCH]
            bs = len(batch_idx)
            # accumulate gradients
            g_table = np.zeros_like(table)
            g_bias = np.zeros_like(bias)
            for b in batch_idx:
                ctx = train_ctx[b]
                y = train_tgt[b]
                h = ngram_hashes(ctx)
                # logits = sum(table[h]) + bias
                logits = table[h].sum(axis=0) + bias
                # softmax + cross-entropy gradient
                logits -= logits.max()
                exp_logits = np.exp(logits, dtype=np.float32)
                probs = exp_logits / exp_logits.sum()
                probs[y] -= 1.0
                # gradient w.r.t. logits is probs
                g_bias += probs
                for hh in h:
                    g_table[hh] += probs
            g_table /= bs
            g_bias /= bs

            t += 1
            # Adam update
            mt = beta1 * mt + (1 - beta1) * g_table
            vt = beta2 * vt + (1 - beta2) * (g_table * g_table)
            m_hat = mt / (1 - beta1 ** t)
            v_hat = vt / (1 - beta2 ** t)
            table -= LR * m_hat / (np.sqrt(v_hat) + eps)

            mb = beta1 * mb + (1 - beta1) * g_bias
            vb = beta2 * vb + (1 - beta2) * (g_bias * g_bias)
            m_hat_b = mb / (1 - beta1 ** t)
            v_hat_b = vb / (1 - beta2 ** t)
            bias -= LR * m_hat_b / (np.sqrt(v_hat_b) + eps)

    # write weights
    magic = 0x484E4748  # "HNGH"
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<IIIII", magic, TABLE_SIZE, C, MAX_NGRAM, ctx_len))
        f.write(table.astype("<f4").tobytes())
        f.write(bias.astype("<f4").tobytes())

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static uint32_t fnv1a_32(const unsigned char *buf, int len) {
    uint32_t h = 0x811c9dc5u;
    for (int i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 0x01000193u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E4748) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t TABLE_SIZE = hd[1], C = hd[2], MAX_NGRAM = hd[3], CTX_LEN = hd[4];
    if (C < 1 || C > 256 || MAX_NGRAM != 4 || CTX_LEN != 16) { fprintf(stderr, "bad header\n"); return 3; }
    size_t table_bytes = (size_t)TABLE_SIZE * C * sizeof(float);
    size_t bias_bytes = C * sizeof(float);
    if (nw != 20 + table_bytes + bias_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *table = (const float *)(hd + 5);
    const float *bias = table + (size_t)TABLE_SIZE * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *ctx = next_rec(x, nx, &pos, &k);
        if (k != CTX_LEN) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, CTX_LEN); return 3; }

        for (int c = 0; c < (int)C; c++) acc[c] = bias[c];

        for (int n = 1; n <= MAX_NGRAM; n++) {
            for (int j = 0; j <= CTX_LEN - n; j++) {
                uint32_t h = fnv1a_32(ctx + j, n) & (TABLE_SIZE - 1);
                const float *row = table + (size_t)h * C;
                for (int c = 0; c < (int)C; c++) acc[c] += row[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < (int)C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```