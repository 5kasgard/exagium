```hypothesis
Factorization Machine (label-fm) with embedding dim 8 captures pairwise feature interactions via low-rank embeddings, crucial for Adult where combinations like education×occupation predict income. It should beat GBDT's 0.8664 at lower inference cost (~1500 ins/item vs 7570) by replacing tree traversal with dense vector ops. Failure mode: if interactions are negligible or higher-order, it matches linear (0.8524) at higher cost.
```
```python
import json, math, struct, sys
import numpy as np

MAGIC = 0x464D4C31  # FML1
SEED = 1
K = 8
LR = 0.01
L2 = 1e-4
BATCH = 256
MAX_EPOCHS = 50
SAMPLES = 600000

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    w0 = np.zeros(C, dtype=np.float32)
    W_lin = rng.normal(0, 0.01, size=(d, 256, C)).astype(np.float32)
    V_emb = rng.normal(0, 0.01, size=(d, 256, K, C)).astype(np.float32)

    params = [w0, W_lin, V_emb]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            scores = np.zeros((B, C), dtype=np.float32)
            scores += w0[None, :]
            for j in range(d):
                scores += W_lin[j, xb[:, j], :]

            for c in range(C):
                sum_k = np.zeros((B, K), dtype=np.float32)
                sum_sq_k = np.zeros((B, K), dtype=np.float32)
                for j in range(d):
                    vv = V_emb[j, xb[:, j], :, c]
                    sum_k += vv
                    sum_sq_k += vv * vv
                inter = 0.5 * np.sum(sum_k * sum_k - sum_sq_k, axis=1)
                scores[:, c] += inter

            max_sc = np.max(scores, axis=1, keepdims=True)
            exp_sc = np.exp(scores - max_sc)
            probs = exp_sc / np.sum(exp_sc, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            grad_w0 = np.sum(probs, axis=0)
            grad_W_lin = np.zeros_like(W_lin)
            grad_V_emb = np.zeros_like(V_emb)

            for j in range(d):
                v_idx = xb[:, j]
                for c in range(C):
                    np.add.at(grad_W_lin[j, :, c], v_idx, probs[:, c])

            for c in range(C):
                sum_k = np.zeros((B, K), dtype=np.float32)
                for j in range(d):
                    sum_k += V_emb[j, xb[:, j], :, c]
                dL_dsumk = probs[:, c, None] * sum_k
                for j in range(d):
                    v_idx = xb[:, j]
                    for kk in range(K):
                        np.add.at(grad_V_emb[j, :, kk, c], v_idx, dL_dsumk[:, kk])

            grad_w0 += L2 * w0
            grad_W_lin += L2 * W_lin
            grad_V_emb += L2 * V_emb

            grads = [grad_w0, grad_W_lin, grad_V_emb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    out = struct.pack("<4i", MAGIC, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V_emb.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16;
    expected += (long)C * 4;
    expected += (long)d * 256 * C * 4;
    expected += (long)d * 256 * K * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *W_lin = p; p += (long)d * 256 * C;
    const float *V_emb = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_k = malloc(sizeof(float) * K);
    float *sum_sq_k = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = w0[c];

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *w_row = W_lin + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) scores[c] += w_row[c];
        }

        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                sum_k[kk] = 0.0f;
                sum_sq_k[kk] = 0.0f;
            }
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                const float *v_row = V_emb + (((long)j * 256 + v) * K) * C + c;
                for (int kk = 0; kk < K; kk++) {
                    float val = v_row[kk * C];
                    sum_k[kk] += val;
                    sum_sq_k[kk] += val * val;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) inter += sum_k[kk] * sum_k[kk] - sum_sq_k[kk];
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```