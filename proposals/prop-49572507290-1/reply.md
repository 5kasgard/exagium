```hypothesis
Family: label-comphash (compositional hashing). We map the 16-byte context through multiple fixed hash tables into learned embeddings, sum them, and classify with a linear layer. This learns distributed n-gram-like features without explicit n-gram enumeration, capturing longer-range patterns than Kneser-Ney while staying extremely fast and small. If dev accuracy ≤ 0.5157, the hypothesis fails.
```

```python
import json, struct, sys, math
import numpy as np

# hyperparameters
H_TABLES = 4          # number of hash tables
M_BUCKETS = 10000     # buckets per table
D_EMBED = 16          # embedding dimension per table
SEED = 1
LR = 3e-3
BATCH = 64
EPOCHS = 10
L2 = 1e-5

FNV_OFFSET = 0xcbf29ce484222325
FNV_PRIME = 0x100000001b3

def fnv1a_64(data, seed):
    h = (seed ^ FNV_OFFSET) & 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    N = len(X_bytes)
    assert all(len(x) == d for x in X_bytes)
    assert all(len(y) == 1 for y in y_bytes)
    y = np.array([b[0] for b in y_bytes], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    # fixed hash seeds per table
    hash_seeds = rng.integers(0, 2**63, size=H_TABLES, dtype=np.uint64)

    # embeddings: [H, M, D]
    emb = (rng.normal(0, 0.01, (H_TABLES, M_BUCKETS, D_EMBED))).astype(np.float32)
    # linear: [H*D, C], bias [C]
    W = (rng.normal(0, 0.01, (H_TABLES * D_EMBED, C))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # precompute hash indices for all examples [N, H]
    indices = np.zeros((N, H_TABLES), dtype=np.int32)
    for i, x in enumerate(X_bytes):
        for h in range(H_TABLES):
            hv = fnv1a_64(x, hash_seeds[h])
            indices[i, h] = hv % M_BUCKETS

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            batch_idx = indices[idx]          # [B, H]
            batch_y = y[idx]                  # [B]

            # gather embeddings
            B = len(idx)
            emb_sum = np.zeros((B, H_TABLES * D_EMBED), dtype=np.float32)
            for h in range(H_TABLES):
                emb_sum[:, h*D_EMBED:(h+1)*D_EMBED] = emb[h, batch_idx[:, h]]

            # forward
            logits = emb_sum @ W + b          # [B, C]
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), batch_y] -= 1.0
            grad_logits = probs / B           # [B, C]

            # gradients
            grad_W = emb_sum.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_emb_sum = grad_logits @ W.T   # [B, H*D]

            # scatter embedding gradients
            grad_emb = np.zeros_like(emb)
            for h in range(H_TABLES):
                np.add.at(grad_emb[h], batch_idx[:, h], grad_emb_sum[:, h*D_EMBED:(h+1)*D_EMBED])
            grad_emb += L2 * emb

            # Adam updates
            t += 1
            for param, grad, m, v in [(emb, grad_emb, m_emb, v_emb),
                                      (W, grad_W, m_W, v_W),
                                      (b, grad_b, m_b, v_b)]:
                m *= beta1; m += (1-beta1)*grad
                v *= beta2; v += (1-beta2)*grad*grad
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    # magic "CMPH" = 0x48504D43 little-endian
    magic = 0x48504D43
    header = struct.pack("<5I Q", magic, H_TABLES, M_BUCKETS, D_EMBED, C, *hash_seeds)
    # but hash_seeds is array; pack individually
    header = struct.pack("<5I", magic, H_TABLES, M_BUCKETS, D_EMBED, C)
    for s in hash_seeds:
        header += struct.pack("<Q", s)
    body = emb.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FNV_OFFSET 0xcbf29ce484222325ULL
#define FNV_PRIME  0x100000001b3ULL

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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static uint64_t fnv1a_64(const unsigned char *data, int len, uint64_t seed) {
    uint64_t h = (seed ^ FNV_OFFSET);
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= FNV_PRIME;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;

    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t*)wbuf;
    if (hd[0] != 0x48504D43) { fprintf(stderr, "bad magic\n"); return 3; }
    int H = hd[1], M = hd[2], D = hd[3], C = hd[4];
    if (C < 1 || C > 256 || H < 1 || M < 1 || D < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    uint64_t *seeds = (uint64_t*)(wbuf + 20);
    float *emb = (float*)(seeds + H);
    float *W = emb + (size_t)H * M * D;
    float *b = W + (size_t)H * D * C;
    size_t expected = 20 + (size_t)H*8 + (size_t)H*M*D*4 + (size_t)H*D*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    float *acc = malloc(sizeof(float) * H * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(acc, 0, sizeof(float) * H * D);
        for (int h = 0; h < H; h++) {
            uint64_t hv = fnv1a_64(xi, 16, seeds[h]);
            int idx = (int)(hv % (uint64_t)M);
            const float *e = emb + ((size_t)h * M + idx) * D;
            for (int d = 0; d < D; d++) acc[h*D + d] += e[d];
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int w = 0; w < H*D; w++) sum += acc[w] * W[(size_t)w * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```