```hypothesis
Family: label-nystroem (Nyström RBF kernel approximation + linear head).
Why: Optdigits benefits from RBF kernels; Nyström gives explicit low-dim features for fast deterministic inference; complementary to tree/linear baselines.
Failure if: dev accuracy ≤ 0.975 or inference cost ≥ 50000 Ir/item.
```

```python
import json, math, struct, sys

import numpy as np

M = 200
K = 80
GAMMA = 1.0 / 64.0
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
    d = card["input"]["bytes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)

    idx = rng.choice(n, size=M, replace=False)
    landmarks = X_norm[idx]

    diff = landmarks[:, None, :] - landmarks[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)
    K_mm = np.exp(-GAMMA * dist2).astype(np.float32)

    evals, evecs = np.linalg.eigh(K_mm)
    signs = np.sign(evecs[0, :])
    signs[signs == 0] = 1.0
    evecs = evecs * signs[None, :]

    idx_top = np.argsort(evals)[-K:][::-1]
    evals_k = evals[idx_top].astype(np.float32)
    evecs_k = evecs[:, idx_top].astype(np.float32)

    inv_sqrt_evals = 1.0 / np.sqrt(np.maximum(evals_k, 1e-10)).astype(np.float32)

    def compute_features(X_batch):
        diff = X_batch[:, None, :] - landmarks[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        k_vec = np.exp(-GAMMA * dist2).astype(np.float32)
        phi = k_vec @ (evecs_k * inv_sqrt_evals[None, :])
        return phi

    Z = compute_features(X_norm)
    k = Z.shape[1]

    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            z, yy = Z[idx_batch], y[idx_batch]
            g = sg(z @ W1 + b1, yy)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x4E595331
    out = struct.pack("<6i", magic, d, M, K, C, 0)
    out += struct.pack("<f", GAMMA)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += landmarks.astype("<f4").tobytes()
    out += evecs_k.astype("<f4").tobytes()
    out += inv_sqrt_evals.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()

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
    if (nw < 24 || hd[0] != 0x4E595331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }

    float *ptr = (float *)(hd + 6);
    float gamma = *ptr++;
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *landmarks = ptr; ptr += (long)M * d;
    float *eigenvecs = ptr; ptr += (long)M * K;
    float *inv_sqrt_evals = ptr; ptr += K;
    float *W = ptr; ptr += (long)K * C;
    float *b = ptr; ptr += C;

    long expected = 24 + 4 + (long)(d + d + M*d + M*K + K + K*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *k_vec = malloc(sizeof(float) * M);
    float *phi = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int m = 0; m < M; m++) {
            float dist2 = 0.0f;
            const float *lm = landmarks + (long)m * d;
            for (int j = 0; j < d; j++) {
                float diff = (xi[j] - mean[j]) / std[j] - lm[j];
                dist2 += diff * diff;
            }
            k_vec[m] = expf(-gamma * dist2);
        }

        for (int j = 0; j < K; j++) {
            float sum = 0.0f;
            float scale = inv_sqrt_evals[j];
            for (int m = 0; m < M; m++) {
                sum += k_vec[m] * eigenvecs[(long)m * K + j];
            }
            phi[j] = sum * scale;
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < K; j++) {
                sum += phi[j] * W[(long)j * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```