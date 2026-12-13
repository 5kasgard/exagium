```hypothesis
Factorization Machine (FM) with rank-4 embeddings for all 14 features.
Captures pairwise interactions crucial for Adult (e.g., education×occupation) while adding only O(d·k) parameters and inference cost over linear.
Expects to beat label-linear (0.8524) on dev accuracy; if it fails to exceed label-linear or its inference cost exceeds label-mlp16, the hypothesis is disproven.
```
```python
import json, math, struct, sys
import numpy as np

K = 4
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 20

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
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n = X.shape[0]
    assert n == y.shape[0]

    rng = np.random.default_rng(SEED)
    bias = np.array([0.0], dtype=np.float32)
    w = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)

    params = [bias, w, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            batch_size = xb.shape[0]

            linear_part = bias[0] + np.sum(w[np.arange(d)[:,None], xb.T], axis=0)
            V_gathered = V[np.arange(d)[:,None], xb.T]
            s_f = V_gathered.sum(axis=0)
            sq_f = (V_gathered**2).sum(axis=0)
            interaction = 0.5 * np.sum(s_f**2 - sq_f, axis=1)
            logit = linear_part + interaction

            sig = 1.0 / (1.0 + np.exp(-logit))
            g = sig - yb

            g_bias = g.mean()
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)
            for j in range(d):
                v = xb[:, j]
                gw[j] = np.bincount(v, weights=g, minlength=256) / batch_size
                V_j_v = V[j, v]
                grad_V_j = g[:, None] * (s_f - V_j_v)
                for f in range(K):
                    gvf = grad_V_j[:, f]
                    gV[j, :, f] = np.bincount(v, weights=gvf, minlength=256) / batch_size

            gw += L2 * w
            gV += L2 * V

            grads = [np.array([g_bias], dtype=np.float32), gw, gV]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v_ = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v_ *= beta2; v_ += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1**t)
                v_hat = v_ / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x464D5F31
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24 & 255};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }
    float *bias = (float *)(wbuf + 16);
    float *linear = (float *)(wbuf + 20);
    float *embed = (float *)(wbuf + 20 + 4L * d * 256);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_f[16], sum_sq_f[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logit = bias[0];
        for (int f = 0; f < K; f++) {
            sum_f[f] = 0.0f;
            sum_sq_f[f] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += linear[(long)j * 256 + v];
            const float *emb = embed + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = emb[f];
                sum_f[f] += val;
                sum_sq_f[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            logit += 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
        }
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```