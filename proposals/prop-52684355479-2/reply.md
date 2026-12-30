```hypothesis
Family: dct-mlp. Uses per-position z-scoring followed by DCT-II (first 9 coefficients) as features, then a 1-hidden-layer MLP (16 ReLU units). DCT captures sinusoidal structure efficiently; anomalies (spike, level shift, frequency change) distort the spectrum. Beats linear models by modeling non-linear interactions in the spectral domain. If dev accuracy <= label-linear, the hypothesis fails.
```
```python
"""dct-mlp: per-position z-score -> DCT-II (9 coeffs) -> MLP(16 ReLU) -> 2-class.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
HIDDEN = 16
NUM_FEAT = 9          # DCT coefficients to keep (0..8)
MAGIC = 0x4443544D    # 'DCTM' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_basis(n, k):
    """Orthogonal DCT-II basis: shape (k, n)."""
    basis = np.zeros((k, n), dtype=np.float32)
    for i in range(k):
        scale = math.sqrt(1.0 / n) if i == 0 else math.sqrt(2.0 / n)
        for j in range(n):
            basis[i, j] = scale * math.cos(math.pi * i * (j + 0.5) / n)
    return basis


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = (X - mu) / sd

    # DCT features
    basis = dct_basis(d, NUM_FEAT)                 # (9, 64)
    Z = Xz @ basis.T                               # (n, 9) float32

    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NUM_FEAT, HIDDEN)) * math.sqrt(6.0 / NUM_FEAT)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            h = np.maximum(z @ W1 + b1, 0, dtype=np.float32)
            g = softmax_grad(h @ W2 + b2, yy)
            gh = (g @ W2.T) * (h > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    header = struct.pack("<5i", MAGIC, d, NUM_FEAT, HIDDEN, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        basis.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* dct-mlp inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x4443544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || F != 9 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20
        + 4L * d * 2                     /* mu, sd */
        + 4L * F * d                     /* basis */
        + 4L * F * H                     /* W1 */
        + 4L * H                         /* b1 */
        + 4L * H * C                     /* W2 */
        + 4L * C;                        /* b2 */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *p = (float *)(wb + 20);
    float *mu = p; p += d;
    float *sd = p; p += d;
    float *basis = p; p += F * d;
    float *W1 = p; p += F * H;
    float *b1 = p; p += H;
    float *W2 = p; p += H * C;
    float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* z-score + DCT */
        for (int f = 0; f < F; f++) {
            float acc = 0.0f;
            const float *bf = basis + f * d;
            for (int j = 0; j < d; j++) {
                float xz = (xi[j] - mu[j]) / sd[j];
                acc += xz * bf[j];
            }
            feat[f] = acc;
        }

        /* MLP forward */
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < F; f++) acc += feat[f] * W1[f * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
            logits[c] = acc;
        }
        /* softmax + argmax */
        float maxl = logits[0];
        for (int c = 1; c < C; c++) if (logits[c] > maxl) maxl = logits[c];
        float sum = 0.0f;
        for (int c = 0; c < C; c++) {
            logits[c] = expf(logits[c] - maxl);
            sum += logits[c];
        }
        unsigned char best = 0;
        float bestp = logits[0] / sum;
        for (int c = 1; c < C; c++) {
            float p = logits[c] / sum;
            if (p > bestp) { bestp = p; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```