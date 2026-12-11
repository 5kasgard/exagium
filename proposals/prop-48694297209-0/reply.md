```hypothesis
Family: label-dct10. A fixed orthonormal DCT front-end extracts the 10 lowest-frequency coefficients from each 8×8 digit; after per-coefficient standardization and ReLU, a tiny linear layer (10×10) predicts the class. The fixed DCT is folded into per-pixel lookup tables (64×256×10 floats), so inference is 64 table lookups (10 adds each), 10 ReLUs, and a 10×10 dense layer – comparable to label-linear's cost but with shift-invariant frequency features. Expect dev accuracy >0.9613 at ~6000 Ir/item. Fails if accuracy ≤0.9613 or Ir/item >10000.
```
```python
"""label-dct10: fixed DCT (10 low-freq coeffs) + ReLU + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
DCT_KEEP = 10  # number of low-frequency DCT coefficients to keep
MAGIC = 0x44435431  # 'DCT1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_basis_8x8():
    """Return orthonormal DCT-II basis for 8x8: shape (64, 64) where basis[k, j] is coeff k for pixel j."""
    # k = u*8 + v, j = x*8 + y
    basis = np.zeros((64, 64), dtype=np.float64)
    for u in range(8):
        for v in range(8):
            k = u * 8 + v
            cu = 1.0 / math.sqrt(8.0) if u == 0 else 0.5
            cv = 1.0 / math.sqrt(8.0) if v == 0 else 0.5
            for x in range(8):
                for y in range(8):
                    j = x * 8 + y
                    val = cu * cv * math.cos((2*x + 1) * u * math.pi / 16.0) * math.cos((2*y + 1) * v * math.pi / 16.0)
                    basis[k, j] = val
    return basis


def lowfreq_indices(n=10):
    """Return indices of n lowest-frequency DCT coefficients (by u+v, then u)."""
    idx = []
    for s in range(15):  # max u+v = 14
        for u in range(8):
            v = s - u
            if 0 <= v < 8:
                idx.append(u * 8 + v)
                if len(idx) == n:
                    return idx
    return idx[:n]


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    # 1. Compute fixed DCT basis and select low-frequency coefficients
    basis_full = dct_basis_8x8()  # (64, 64)
    keep_idx = lowfreq_indices(DCT_KEEP)
    basis = basis_full[keep_idx, :].astype(np.float32)  # (K, 64)

    # 2. Project training data to raw coefficients
    raw = X.astype(np.float32) @ basis.T  # (n, K)

    # 3. Standardize per coefficient
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std == 0] = 1.0
    z = (raw - mean) / std

    # 4. ReLU activation
    h = np.maximum(z, 0.0).astype(np.float32)  # (n, K)

    # 5. Train linear classifier on h (logistic regression with Adam)
    n, K = h.shape
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            hh, yy = h[idx], y[idx]
            # softmax gradient
            logits = hh @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            # gradients
            gW = hh.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # 6. Fold 1/std into W for inference: Wprime[k, c] = W[k, c] / std[k]
    Wprime = (W / std[:, None]).astype(np.float32)  # (K, C)
    b = b.astype(np.float32)
    mean = mean.astype(np.float32)

    # 7. Build per-pixel lookup table T: for each pixel j (0..63), value v (0..255), coeff k (0..K-1)
    # T[j, v, k] = basis[k, j] * v
    T = np.zeros((d, 256, K), dtype=np.float32)
    for j in range(d):
        for v in range(256):
            T[j, v, :] = basis[:, j] * v

    # 8. Write weights.bin
    # Layout: magic, d, K, C; then T (d*256*K), mean (K), Wprime (K*C), b (C)
    header = struct.pack("<4i", MAGIC, d, K, C)
    out = header + T.tobytes() + mean.tobytes() + Wprime.tobytes() + b.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dct10 inference: ./infer weights.bin in.rec N
 * Fixed DCT (10 low-freq) -> ReLU -> linear. Per-pixel lookup tables for DCT. */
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
    if (nw < 16 || hd[0] != 0x44435431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 10 || C != 10) { fprintf(stderr, "unexpected dims %d %d %d\n", d, K, C); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * K + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *mean = T + (long)d * 256 * K;
    const float *Wprime = mean + K;
    const float *bias = Wprime + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float raw_coeff[10];
    float score[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int kk = 0; kk < K; kk++) raw_coeff[kk] = 0.0f;
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *tp = T + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) raw_coeff[kk] += tp[kk];
        }

        for (int c = 0; c < C; c++) score[c] = bias[c];
        for (int kk = 0; kk < K; kk++) {
            float h = raw_coeff[kk] - mean[kk];
            if (h < 0.0f) h = 0.0f;
            if (h != 0.0f) {
                const float *wp = Wprime + (long)kk * C;
                for (int c = 0; c < C; c++) score[c] += wp[c] * h;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```