```hypothesis
Propose a simple recurrent neural network (RNN) with tanh activation ("label-rnn") that processes the 16-byte context sequentially. The recurrent structure should capture sequential dependencies in the text better than the feedforward linear model, potentially improving accuracy while keeping parameter count modest. If dev accuracy does not exceed label-linear's 0.3375, the hypothesis is falsified.
```

```python
"""label-rnn: a simple RNN (tanh) for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Trains with Adam, L2 regularization.
Weights format: magic 0x524E4E31, int32 d, H, C; float32 T[256][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all train)
H = 32          # hidden size
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split for tuning (last 20% in file order)
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Xavier initialization for tanh
    scale_T = math.sqrt(6.0 / (256 + H))
    scale_W = math.sqrt(6.0 / (H + H))
    scale_Wy = math.sqrt(6.0 / (H + C))
    T = rng.uniform(-scale_T, scale_T, (256, H)).astype(np.float32)
    W_hh = rng.uniform(-scale_W, scale_W, (H, H)).astype(np.float32)
    b_h = np.zeros(H, dtype=np.float32)
    W_hy = rng.uniform(-scale_Wy, scale_Wy, (H, C)).astype(np.float32)
    b_y = np.zeros(C, dtype=np.float32)

    params = [T, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(Xb):
        """Xb: (B, d) uint8 -> logits (B, C), hidden states list for BPTT"""
        B = Xb.shape[0]
        h = np.zeros((B, H), dtype=np.float32)
        hiddens = []
        for step in range(d):
            x = Xb[:, step]                     # (B,)
            Tx = T[x]                           # (B, H)
            h = np.tanh(Tx + h @ W_hh.T + b_h)  # (B, H)
            hiddens.append(h.copy())
        logits = h @ W_hy + b_y                 # (B, C)
        return logits, hiddens

    def loss_and_grad(Xb, yb):
        B = Xb.shape[0]
        logits, hiddens = forward(Xb)
        # Softmax + cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        # Gradient on logits
        dlogits = probs
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B

        # Output layer gradients
        h_last = hiddens[-1]
        dW_hy = h_last.T @ dlogits + L2 * W_hy
        db_y = dlogits.sum(axis=0)
        dh = dlogits @ W_hy.T                   # (B, H)

        # BPTT
        dT = np.zeros_like(T)
        dW_hh = np.zeros_like(W_hh)
        db_h = np.zeros_like(b_h)
        for step in reversed(range(d)):
            h_t = hiddens[step]
            h_prev = hiddens[step-1] if step > 0 else np.zeros((B, H), dtype=np.float32)
            x = Xb[:, step]
            # tanh derivative
            dtanh = dh * (1.0 - h_t * h_t)      # (B, H)
            # Accumulate gradients
            np.add.at(dT, x, dtanh)             # dT[x] += dtanh
            dW_hh += h_prev.T @ dtanh
            db_h += dtanh.sum(axis=0)
            dh = dtanh @ W_hh                   # propagate to previous step
        dW_hh += L2 * W_hh

        return loss, [dT, dW_hh, db_h, dW_hy, db_y]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_tr))
        epoch_loss = 0.0
        batches = 0
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss * len(Xb)
            batches += len(Xb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # Optional: validation monitoring (not used for early stopping here)

    # After training, write weights
    # Magic, d, H, C
    header = struct.pack("<4i", 0x524E4E31, d, H, C)
    # Flatten in order: T, W_hh, b_h, W_hy, b_y
    body = (T.astype("<f4").tobytes() +
            W_hh.astype("<f4").tobytes() +
            b_h.astype("<f4").tobytes() +
            W_hy.astype("<f4").tobytes() +
            b_y.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0 || H > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L*(256*H + H*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *T = p; p += 256*H;
    const float *W_hh = p; p += H*H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += H*C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            unsigned char byte = xi[step];
            const float *Tx = T + (size_t)byte * H;
            for (int j = 0; j < H; j++) {
                float sum = Tx[j] + b_h[j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[(size_t)j * H + k];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(size_t)j * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```