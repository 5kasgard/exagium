```hypothesis
Family: label-rff (Random Fourier Features for RBF kernel approximation). 
Why: Optdigits benefits from non-linear boundaries; RFF with a fixed random first layer (cosine features) approximates an RBF kernel SVM but trains a simple linear model on top, yielding strong accuracy with fast inference (dense matvec + cos). The 64D z-scored inputs suit kernel methods. 
Failure signal: Dev accuracy < 0.975 or instructions/item > 30K (slower than label-gbdt).
```
```python
"""label-rff: Random Fourier Features + linear classifier for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Fixed random projection (cosine features) approximating RBF kernel, then linear Adam training.
Exports: magic 0x52464631, d, D, C; float32 mu[d], inv_sigma[d], W_rff[D][d], b_rff[D], W_lin[D][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning split used)
D = 128          # number of random Fourier features
GAMMA = 0.01     # RBF kernel parameter: k(x,y)=exp(-GAMMA*||x-y||^2); W ~ N(0, 2*GAMMA)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-pixel z-scoring on full training set
    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    inv_sigma = 1.0 / sigma
    Z = (X.astype(np.float32) - mu) * inv_sigma  # (n, d)

    # Random Fourier Features: W_rff ~ N(0, 2*GAMMA), b_rff ~ Uniform(0, 2pi)
    std_w = math.sqrt(2.0 * GAMMA)
    W_rff = (rng.normal(0.0, std_w, size=(D, d))).astype(np.float32)
    b_rff = (rng.uniform(0.0, 2.0 * math.pi, size=D)).astype(np.float32)

    # Compute features: Phi = sqrt(2/D) * cos(Z @ W_rff.T + b_rff)
    scale_phi = math.sqrt(2.0 / D)
    Phi = np.cos(Z @ W_rff.T + b_rff) * scale_phi  # (n, D)

    # Train linear classifier on Phi with Adam (same as label-linear)
    n, k = Phi.shape
    W_lin = np.zeros((k, C), np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi, yy = Phi[idx], y[idx]
            logits = phi @ W_lin + b_lin
            g = softmax_grad(logits, yy)
            grads = [phi.T @ g + L2 * W_lin, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d, D, C; mu[d], inv_sigma[d], W_rff[D][d], b_rff[D], W_lin[D][C], b_lin[C]
    magic = 0x52464631  # 'RFF1'
    out = struct.pack("<4i", magic, d, D, C)
    out += mu.astype("<f4").tobytes()
    out += inv_sigma.astype("<f4").tobytes()
    out += W_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rff: Random Fourier Features + linear classifier.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class index. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    long expected = 16 + 4L * (d + d + (long)D * d + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *mu = ptr; ptr += d;
    const float *inv_sigma = ptr; ptr += d;
    const float *W_rff = ptr; ptr += (long)D * d;
    const float *b_rff = ptr; ptr += D;
    const float *W_lin = ptr; ptr += (long)D * C;
    const float *b_lin = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    const float scale_phi = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mu[j]) * inv_sigma[j];
        }

        for (int u = 0; u < D; u++) {
            float sum = b_rff[u];
            const float *wrow = W_rff + (long)u * d;
            for (int j = 0; j < d; j++) {
                sum += x_norm[j] * wrow[j];
            }
            phi[u] = scale_phi * cosf(sum);
        }

        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int u = 0; u < D; u++) {
                sum += phi[u] * W_lin[(long)u * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(phi); free(scores);
    if (x) free(x);
    return 0;
}
```