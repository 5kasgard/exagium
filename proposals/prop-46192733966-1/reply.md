```hypothesis
Family: label-rbf. Radial Basis Function network with 3 prototypes per class (30 total), trained end-to-end with Adam. Well-suited for digit recognition where classes form compact clusters in pixel space. Precomputed squared-difference lookup tables yield fast inference. Fails if prototypes collapse or gamma explodes, showing accuracy <= label-linear (0.9613).
```
```python
import json, math, struct, sys
import numpy as np

K_PER_CLASS = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
GAMMA_INIT = 0.1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_per_class(X, y, C, k_per_class, rng):
    d = X.shape[1]
    K = C * k_per_class
    protos = np.zeros((K, d), np.float32)
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            protos[c*k_per_class:(c+1)*k_per_class] = rng.uniform(0, 16, (k_per_class, d))
            continue
        idx = rng.integers(len(Xc))
        cents = [Xc[idx].astype(np.float32)]
        for _ in range(k_per_class - 1):
            dists = np.min(np.sum((Xc[:, None] - np.array(cents)[None])**2, axis=2), axis=1)
            probs = dists / (dists.sum() + 1e-8)
            idx = rng.choice(len(Xc), p=probs)
            cents.append(Xc[idx].astype(np.float32))
        cents = np.array(cents)
        for _ in range(20):
            dists = np.sum((Xc[:, None] - cents[None])**2, axis=2)
            assign = np.argmin(dists, axis=1)
            new_cents = np.zeros_like(cents)
            for i in range(k_per_class):
                mask = assign == i
                if mask.any():
                    new_cents[i] = Xc[mask].mean(axis=0)
                else:
                    new_cents[i] = cents[i]
            if np.allclose(cents, new_cents):
                break
            cents = new_cents
        protos[c*k_per_class:(c+1)*k_per_class] = cents
    return protos

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    K = C * K_PER_CLASS
    rng = np.random.default_rng(SEED)

    protos = kmeans_per_class(X, y, C, K_PER_CLASS, rng)
    gamma = np.array([GAMMA_INIT], dtype=np.float32)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)

    Xf = X.astype(np.float32)
    n = Xf.shape[0]

    params = [protos, gamma, W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(scores, y_idx):
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xf[idx], y[idx]
            bsz = len(yb)

            diff = xb[:, None, :] - protos[None, :, :]
            dists = np.sum(diff * diff, axis=2)
            rbf = np.exp(-gamma[0] * dists)
            scores = rbf @ W + b

            g_scores = softmax_grad(scores, yb)

            g_W = rbf.T @ g_scores + L2 * W
            g_b = g_scores.sum(axis=0) + L2 * b

            g_rbf = g_scores @ W.T
            g_dists = g_rbf * (-gamma[0]) * rbf
            g_gamma = np.array([np.sum(g_dists * dists)], dtype=np.float32)

            g_protos = np.zeros_like(protos)
            for k in range(K):
                gdk = g_dists[:, k]
                g_protos[k] = 2.0 * (protos[k] * gdk.sum() - (gdk[:, None] * xb).sum(axis=0)) + L2 * protos[k]

            grads = [g_protos, g_gamma, g_W, g_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            if gamma[0] <= 0:
                gamma[0] = 1e-4

    v_range = np.arange(256, dtype=np.float32)
    sqdiff = (protos[:, :, None] - v_range[None, None, :]) ** 2
    sqdiff_flat = sqdiff.transpose(0, 1, 2).reshape(-1).astype(np.float32)

    magic = 0x52424631
    out = struct.pack("<4if", magic, d, K, C, gamma[0])
    out += sqdiff_flat.tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    float gamma = *(float *)(hd + 4);
    const float *sqdiff = (const float *)(hd + 5);
    const float *W = sqdiff + (long)K * d * 256;
    const float *b = W + (long)K * C;
    long expected = 20 + 4L * ((long)K * d * 256 + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *rbf = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            const float *sq = sqdiff + (long)kk * d * 256;
            for (int j = 0; j < d; j++) {
                sum += sq[j * 256 + xi[j]];
            }
            rbf[kk] = expf(-gamma * sum);
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int kk = 0; kk < K; kk++) {
            float r = rbf[kk];
            const float *w = W + (long)kk * C;
            for (int c = 0; c < C; c++) scores[c] += r * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```