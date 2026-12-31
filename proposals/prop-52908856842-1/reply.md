```hypothesis
Family: label-dft-mag. This task involves detecting anomalies in 64-sample quantized sinusoids. A linear model on raw bytes cannot capture periodic structure well. Computing the DFT magnitude spectrum (33 bins) provides translation-invariant frequency features where anomalies (spikes, level shifts, frequency changes) manifest as distinct spectral perturbations. A logistic regression on these 33 magnitudes is a small nonlinear model (sqrt after linear DFT) that should exceed linear accuracy with modest compute (~2k FLOPs/item). Failure would be dev accuracy ≤ label-linear (0.9695) or instructions > 50k.
```
```python
"""label-dft-mag: DFT magnitude features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4446544D, d=64, F=33, C=2; float32 DFT_real[F*d], DFT_imag[F*d], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
D = 64
F = 33  # rfft bins for 64 real samples

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    C = card["classes"]
    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # dequantize: (x+4)/8*255 -> x = byte*8/255 - 4
    X = X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0
    # split last 20% for validation (tuning)
    val_sz = n // 5
    tr_idx = np.arange(n - val_sz)
    val_idx = np.arange(n - val_sz, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    # precompute DFT matrix (real and imag) for rfft
    # We'll use numpy to get the exact basis, then store it.
    # DFT matrix for real input: for each frequency k=0..32, we have cos and sin.
    # Actually numpy.fft.rfft uses exp(-2j*pi*k*n/N). We'll compute the real and imag parts.
    N = D
    DFT_real = np.zeros((F, N), dtype=np.float32)
    DFT_imag = np.zeros((F, N), dtype=np.float32)
    for k in range(F):
        for n_idx in range(N):
            angle = -2.0 * math.pi * k * n_idx / N
            DFT_real[k, n_idx] = math.cos(angle)
            DFT_imag[k, n_idx] = math.sin(angle)
    # Normalization: numpy.fft.rfft does not normalize. We'll keep as is (magnitude scaling doesn't matter for linear classifier).
    # Compute features for training and validation
    def compute_mag(X_batch):
        # X_batch: (m, 64)
        real_part = X_batch @ DFT_real.T  # (m, F)
        imag_part = X_batch @ DFT_imag.T  # (m, F)
        mag = np.sqrt(real_part**2 + imag_part**2)
        return mag.astype(np.float32)
    Z_tr = compute_mag(X_tr)
    Z_val = compute_mag(X_val)
    # Train logistic regression with Adam on Z_tr
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(tr_idx)))
    for epoch in range(epochs):
        order = rng.permutation(len(tr_idx))
        for s in range(0, len(tr_idx), BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            # forward
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        val_logits = Z_val @ W + b
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [W.copy(), b.copy()]
    # retrain on full data with best params? We'll just use the best params from validation.
    # But the rules: choose settings on tuning split, then train on all of train.
    # So we should retrain on full training set using the same hyperparameters (no early stopping).
    # We'll retrain from scratch on full data for the same number of epochs.
    Z_full = compute_mag(X)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Write weights.bin
    # magic, d, F, C
    out = struct.pack("<4i", 0x4446544D, D, F, C)
    out += DFT_real.astype("<f4").tobytes()
    out += DFT_imag.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-dft-mag inference: ./infer weights.bin in.rec N
 * Weights: magic 0x4446544D, d=64, F=33, C=2; float32 DFT_real[F*d], DFT_imag[F*d], W[F*C], b[C].
 * Input record: 64 bytes. Output: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x4446544D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 33 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)F * d * 2 + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *DFT_real = (const float *)(hd + 4);
    const float *DFT_imag = DFT_real + (long)F * d;
    const float *W = DFT_imag + (long)F * d;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_f = malloc(sizeof(float) * d);
    float *real_part = malloc(sizeof(float) * F);
    float *imag_part = malloc(sizeof(float) * F);
    float *mag = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // dequantize: byte * 8/255 - 4
        for (int j = 0; j < d; j++) {
            x_f[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        }
        // DFT: real_part[f] = sum_j x_f[j] * DFT_real[f*d + j]
        for (int f = 0; f < F; f++) {
            float sum_r = 0.0f, sum_i = 0.0f;
            const float *Dr = DFT_real + (long)f * d;
            const float *Di = DFT_imag + (long)f * d;
            for (int j = 0; j < d; j++) {
                float xv = x_f[j];
                sum_r += xv * Dr[j];
                sum_i += xv * Di[j];
            }
            real_part[f] = sum_r;
            imag_part[f] = sum_i;
        }
        // magnitude
        for (int f = 0; f < F; f++) {
            mag[f] = sqrtf(real_part[f]*real_part[f] + imag_part[f]*imag_part[f]);
        }
        // linear classifier
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) {
                sum += mag[f] * W[(long)f * C + c];
            }
            scores[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```