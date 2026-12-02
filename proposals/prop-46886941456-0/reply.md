```hypothesis
Family: label-poly2 (degree-2 polynomial features + linear classifier).
Why: Digits are defined by stroke interactions (pixel pairs); quadratic features capture this explicitly without hidden layers.
Failure: Dev accuracy ≤ 0.9613 (label-linear) means pairwise interactions don't help beyond linear on this dataset.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def poly_features(X):
    """X: (n, 64) uint8 -> (n, 2145) float32: bias, linear, quadratic (i<=j)"""
    n, d = X.shape
    n_quad = d * (d + 1) // 2
    n_feat = 1 + d + n_quad
    phi = np.empty((n, n_feat), dtype=np.float32)
    phi[:, 0] = 1.0
    phi[:, 1:1+d] = X.astype(np.float32)
    idx = 1 + d
    for i in range(d):
        for j in range(i, d):
            phi[:, idx] = X[:, i].astype(np.float32) * X[:, j].astype(np.float32)
            idx += 1
    assert idx == n_feat
    return phi


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Phi = poly_features(X_bytes)
    n, D = Phi.shape

    mu = Phi.mean(axis=0)
    sigma = Phi.std(axis=0)
    sigma[sigma == 0] = 1.0
    Phi_norm = (Phi - mu) / sigma

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            phi_b = Phi_norm[idx]
            y_b = y[idx]
            logits = phi_b @ W + b
            g = softmax_grad(logits, y_b)
            grad_W = phi_b.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x504F4C32
    out = struct.pack("<4i", magic, card["input"]["bytes"], D, C)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2*D + (long)D*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sigma = mu + D;
    const float *W = sigma + D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int idx = 0;
        phi[idx++] = 1.0f;
        for (int j = 0; j < d; j++) {
            phi[idx++] = (float)xi[j];
        }
        for (int i1 = 0; i1 < d; i1++) {
            float xi1 = (float)xi[i1];
            for (int i2 = i1; i2 < d; i2++) {
                phi[idx++] = xi1 * (float)xi[i2];
            }
        }
        if (idx != D) { fprintf(stderr, "feature count mismatch\n"); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < D; f++) {
            float val = (phi[f] - mu[f]) / sigma[f];
            if (val != val) val = 0.0f;
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) {
                scores[c] += val * wf[c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(phi);
    free(scores);
    return 0;
}
```