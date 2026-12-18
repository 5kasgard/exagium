```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, global max-pool, linear) captures local temporal patterns (spikes, level shifts, frequency changes) better than a linear model on raw bytes. It adds only ~60 parameters and a few hundred FLOPs per item. If dev accuracy does not exceed label-linear by >0.5%, the family is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: input (1,64) -> Conv1d(1,8,k=3,pad=1) -> ReLU -> GlobalMaxPool -> Linear(8,2).
Exported as float32: magic 0x434E4E31, d=64, F=8, K=3, C=2;
conv_w[F][K], conv_b[F], fc_w[C][F], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequant(buf):
    # (x+4)/8*255 -> x = (byte/255)*8 - 4
    return (np.frombuffer(buf, dtype=np.uint8).astype(np.float32) / 255.0 * 8.0 - 4.0)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # split for validation (last 20%)
    val_n = int(n * VAL_FRAC)
    train_n = n - val_n
    X_tr, X_val = X_bytes[:train_n], X_bytes[train_n:]
    y_tr, y_val = y[:train_n], y[train_n:]

    # dequantize
    X_tr = dequant(X_tr.tobytes()).reshape(train_n, 1, 64)
    X_val = dequant(X_val.tobytes()).reshape(val_n, 1, 64)

    rng = np.random.default_rng(SEED)
    F, K = 8, 3
    # conv weights: (F, 1, K) -> (F, K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (N, 1, 64)
        N = x.shape[0]
        # conv with padding=1
        pad_x = np.pad(x, ((0, 0), (0, 0), (1, 1)), mode='constant')
        out = np.zeros((N, F, 64), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, f, :] += pad_x[:, 0, k:k+64] * conv_w[f, k]
        out += conv_b.reshape(1, F, 1)
        out = np.maximum(out, 0)  # ReLU
        # global max pool
        pooled = out.max(axis=2)  # (N, F)
        # linear
        logits = pooled @ fc_w.T + fc_b
        return logits, out, pooled

    def loss_grad(logits, y):
        # cross entropy gradient
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs.astype(np.float32) / len(y)

    best_val_acc = -1
    best_params = None
    best_epoch = 0
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / train_n))
    for epoch in range(max_epochs):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, conv_out, pooled = forward(xb)
            g_logits = loss_grad(logits, yb)
            # fc grads
            g_fc_w = g_logits.T @ pooled + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            # pooled grad
            g_pooled = g_logits @ fc_w
            # ReLU grad
            g_conv_out = g_pooled[:, :, None] * (conv_out > 0)
            # conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_conv_out.sum(axis=(0, 2))
            pad_x = np.pad(xb, ((0, 0), (0, 0), (1, 1)), mode='constant')
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = (pad_x[:, 0, k:k+64] * g_conv_out[:, f, :]).sum() + L2 * conv_w[f, k]
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        logits_val, _, _ = forward(X_val)
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
    # retrain on all data for best_epoch+1 epochs
    print(f"best val acc {best_val_acc:.4f} at epoch {best_epoch}", file=sys.stderr)
    params = best_params
    conv_w, conv_b, fc_w, fc_b = params

    # export
    magic = 0x434E4E31  # 'CNN1'
    d = 64
    out = struct.pack("<5i", magic, d, F, K, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized). Output: 1-byte class (0/1).
 * Weights format: magic 0x434E4E31, int32 d=64, F=8, K=3, C=2;
 * float32 conv_w[F][K], conv_b[F], fc_w[C][F], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += C * F;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[8][64];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // dequantize to float[-4,4]
        float in[64];
        for (int j = 0; j < 64; j++) in[j] = xi[j] / 255.0f * 8.0f - 4.0f;
        // conv with padding=1
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < 64; t++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    float val = (idx >= 0 && idx < 64) ? in[idx] : 0.0f;
                    acc += val * conv_w[f * K + kk];
                }
                conv_out[f][t] = acc > 0 ? acc : 0; // ReLU
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f][0];
            for (int t = 1; t < 64; t++) if (conv_out[f][t] > mx) mx = conv_out[f][t];
            pooled[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * fc_w[c * F + f];
            logits[c] = acc;
        }
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```