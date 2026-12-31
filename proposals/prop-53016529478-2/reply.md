```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 3, ReLU, global max-pool, linear) that exploits local temporal structure of the 64-sample windows. Anomalies (spike, level shift, frequency change) are local and translation-invariant, so convolutional filters should detect them better than a linear model. The model has ~180 parameters, so inference is fast (≈ few hundred ops/item). If dev accuracy does not beat label-linear by ≥0.5 pp, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score → conv1d(8 filters, kernel=3, pad=1) → ReLU → global max-pool → linear(2) → softmax.
Training: Adam lr=1e-2, L2=1e-4, batch=64, epochs=200 with early stopping on last 20% validation split,
then retrain on full train set for the best epoch count.
Weights format (little-endian):
  magic 0x434E4E31 ('CNN1'), int32 d=64, F=8, K=3, C=2
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 lin_w[C][F], lin_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-2, 1e-4, 64, 200
VAL_FRAC = 0.2  # last 20% for tuning
F, K = 8, 3     # 8 filters, kernel 3
C = 2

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position z-score statistics on full train set (used for both training and inference)
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0) + 1e-6
    Xz = (Xf - mean) / std

    # split for validation (last 20% in file order)
    val_n = int(n * VAL_FRAC)
    tr_n = n - val_n
    idx_tr = np.arange(tr_n)
    idx_val = np.arange(tr_n, n)

    # model parameters
    conv_w = rng.normal(0, math.sqrt(2.0/(K*1)), (F, K)).astype(np.float32)  # He init
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0/F), (C, F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xz, training=True):
        """xz: (B, d) -> logits (B, C), also returns intermediates for backward"""
        B = xz.shape[0]
        # conv: (B, d, F)
        # pad with zeros on both sides (pad=1)
        xp = np.pad(xz, ((0,0),(1,1)), mode='constant')  # (B, d+2)
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:,:,f] += xp[:, k:k+d] * conv_w[f, k]
        conv_out += conv_b
        relu_out = np.maximum(conv_out, 0)
        # global max pool over time
        pool_out = relu_out.max(axis=1)  # (B, F)
        logits = pool_out @ lin_w.T + lin_b  # (B, C)
        return logits, (xz, conv_out, relu_out, pool_out)

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        # softmax + cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # gradient of loss w.r.t logits
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        return loss, dlogits

    def backward(dlogits, cache):
        xz, conv_out, relu_out, pool_out = cache
        B = xz.shape[0]
        # linear layer gradients
        dlin_w = dlogits.T @ pool_out  # (C, F)
        dlin_b = dlogits.sum(axis=0)
        dpool = dlogits @ lin_w  # (B, F)
        # max pool gradient: route to max positions
        drelu = np.zeros_like(relu_out)
        for b in range(B):
            for f in range(F):
                max_pos = np.argmax(relu_out[b,:,f])
                drelu[b, max_pos, f] = dpool[b, f]
        # ReLU gradient
        dconv = drelu * (conv_out > 0)
        # conv gradients
        dconv_w = np.zeros_like(conv_w)
        dconv_b = dconv.sum(axis=(0,1))
        xp = np.pad(xz, ((0,0),(1,1)), mode='constant')
        for f in range(F):
            for k in range(K):
                dconv_w[f, k] = (xp[:, k:k+d] * dconv[:,:,f]).sum()
        # input gradient (not needed for parameter update)
        return dconv_w, dconv_b, dlin_w, dlin_b

    def evaluate(xz, y):
        logits, _ = forward(xz, training=False)
        preds = logits.argmax(axis=1)
        return (preds == y).mean()

    # --- training on train split with validation monitoring ---
    best_val_acc = -1
    best_epoch = 0
    best_params = None
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(tr_n)
        for s in range(0, tr_n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xz[idx], y[idx]
            logits, cache = forward(xb)
            loss, dlogits = loss_and_grad(logits, yb)
            grads = backward(dlogits, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)
        val_acc = evaluate(Xz[idx_val], y[idx_val])
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    # --- retrain on full dataset for best_epoch epochs ---
    conv_w, conv_b, lin_w, lin_b = best_params
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xz[idx], y[idx]
            logits, cache = forward(xb)
            loss, dlogits = loss_and_grad(logits, yb)
            grads = backward(dlogits, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # --- write weights ---
    # magic, d, F, K, C
    out = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()  # conv_w (F, K)
    out += params[1].astype("<f4").tobytes()  # conv_b (F,)
    out += params[2].astype("<f4").tobytes()  # lin_w (C, F)
    out += params[3].astype("<f4").tobytes()  # lin_b (C,)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   uint32 magic=0x434E4E31, int32 d=64, F=8, K=3, C=2
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 lin_w[C][F], lin_b[C]
 */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t*)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L*(d + d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float*)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F*K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + C*F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xz[64];
    float conv_out[64][8];
    float pool_out[8];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // z-score
        for (int j = 0; j < d; j++) xz[j] = (xi[j] - mean[j]) / std[j];
        // conv + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // kernel centered, pad=1
                    float val = (idx >= 0 && idx < d) ? xz[idx] : 0.0f;
                    sum += val * conv_w[f*K + kk];
                }
                conv_out[t][f] = sum > 0 ? sum : 0;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > mx) mx = conv_out[t][f];
            pool_out[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[c*F + f];
            logits[c] = sum;
        }
        // argmax (first max wins)
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```