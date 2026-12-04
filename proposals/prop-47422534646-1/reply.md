```hypothesis
Hashed n-gram embeddings (FastText-style) with n=1..4 capture local statistics like Kneser-Ney but generalize via dense vectors.
Embedding dim 16, 65536 buckets, linear output. Expect >0.52 dev accuracy at ~2000 insn/item.
Failure: accuracy ≤0.5157 or cost ≥5000 insn/item.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 10
E = 16
N_BUCKETS = 65536
MAX_N = 4

def fnv1a_32(buf):
    h = 0x811c9dc5
    for b in buf:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Precompute n-gram bucket indices for each example
    max_ngrams = sum(d - l + 1 for l in range(1, MAX_N+1))
    buckets = np.zeros((n, max_ngrams), dtype=np.uint32)
    mask = np.zeros((n, max_ngrams), dtype=np.bool_)
    for i in range(n):
        pos = 0
        for L in range(1, MAX_N+1):
            for start in range(0, d - L + 1):
                h = fnv1a_32(X[i, start:start+L])
                buckets[i, pos] = h & (N_BUCKETS - 1)
                mask[i, pos] = True
                pos += 1

    rng = np.random.default_rng(SEED)
    emb = (rng.uniform(-1, 1, (N_BUCKETS, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    W2 = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            bkt = buckets[idx]          # (B, max_ngrams)
            msk = mask[idx]             # (B, max_ngrams)
            yy = y[idx]

            # Sum embeddings
            e = emb[bkt]                # (B, max_ngrams, E)
            e *= msk[:, :, None]
            h = e.sum(axis=1)           # (B, E)

            logits = h @ W2 + b2        # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)

            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T

            # Sparse gradient for embeddings
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, bkt[msk], grad_h.repeat(msk.sum(axis=1), axis=0))
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, N_BUCKETS, E, C, MAX_N, then emb, W2, b2
    magic = 0x484E4746  # 'FNGH'
    header = struct.pack("<5i", magic, N_BUCKETS, E, C, MAX_N)
    out = header + emb.astype("<f4").tobytes() + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static uint32_t fnv1a_32(const unsigned char *buf, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i=0;i<len;i++) {
        h ^= buf[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx=0, N = atol(argv[3]), pos=0;
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x484E4746) { fprintf(stderr, "bad weights\n"); return 3; }
    int N_BUCKETS = hd[1], E = hd[2], C = hd[3], MAX_N = hd[4];
    if (C < 1 || C > 256 || E < 1 || N_BUCKETS < 1 || MAX_N < 1 || MAX_N > 16) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    size_t exp = 20 + (size_t)N_BUCKETS * E * 4 + (size_t)E * C * 4 + (size_t)C * 4;
    if (nw != (long)exp) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float*)(hd + 5);
    const float *W2 = emb + (size_t)N_BUCKETS * E;
    const float *b2 = W2 + (size_t)E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(E * sizeof(float));
    float *sc = malloc(C * sizeof(float));

    for (long i=0;i<N;i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, E * sizeof(float));
        for (int L=1; L<=MAX_N; L++) {
            for (int start=0; start<=16-L; start++) {
                uint32_t bucket = fnv1a_32(xi+start, L) & (N_BUCKETS - 1);
                const float *e = emb + (size_t)bucket * E;
                for (int j=0;j<E;j++) h[j] += e[j];
            }
        }
        for (int c=0;c<C;c++) sc[c] = b2[c];
        for (int j=0;j<E;j++) {
            float hj = h[j];
            if (hj == 0.0f) continue;
            const float *w = W2 + (size_t)j * C;
            for (int c=0;c<C;c++) sc[c] += hj * w[c];
        }
        unsigned char best = 0;
        for (int c=1;c<C;c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```