```hypothesis
Family: label-cnn1d — a tiny 1D CNN with global average pooling.
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns in the 64‑sample sinusoid windows. A 1‑layer convolution with a few filters can detect these motifs better than a linear model, while staying extremely small (≈100–400 params) and fast at inference.
Failure signal: If dev accuracy does not beat label-linear by ≥0.5 % the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for fixed-length byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys, itertools

import numpy as np

# ---- record I/O (same as label-linear) ----
def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

# ---- CNN model in numpy ----
class CNN1D:
    def __init__(self, d, F, K, C, rng):
        self.d, self.F, self.K, self.C = d, F, K, C
        # conv weights: [F, K], bias: [F]
        self.Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
        self.bc = np.zeros(F, np.float32)
        # fc weights: [F, C], bias: [C]
        self.Wf = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        self.bf = np.zeros(C, np.float32)

    def forward(self, X):          # X: [N, d] normalized
        N = X.shape[0]
        # conv
        L = self.d - self.K + 1
        conv_out = np.zeros((N, self.F, L), np.float32)
        for f in range(self.F):
            for k in range(self.K):
                conv_out[:, f, :] += X[:, k:k+L].astype(np.float32) * self.Wc[f, k]
            conv_out[:, f, :] += self.bc[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global average pooling
        pooled = conv_out.mean(axis=2)          # [N, F]
        # linear
        logits = pooled @ self.Wf + self.bf     # [N, C]
        return logits, conv_out, pooled

    def backward(self, X, y, logits, conv_out, pooled, lr, l2, opt_state):
        N = X.shape[0]
        L = self.d - self.K + 1
        # softmax gradient
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(N), y] -= 1.0
        P /= N                                  # [N, C]

        # fc gradients
        gWf = pooled.T @ P + l2 * self.Wf
        gbf = P.sum(axis=0)
        # backprop to pooled
        g_pooled = P @ self.Wf.T                # [N, F]

        # backprop through average pooling
        g_conv = g_pooled[:, :, None] / L       # [N, F, L]

        # backprop through ReLU
        g_conv[conv_out <= 0] = 0

        # conv gradients
        gWc = np.zeros_like(self.Wc)
        gbc = np.zeros_like(self.bc)
        for f in range(self.F):
            for k in range(self.K):
                gWc[f, k] = np.sum(X[:, k:k+L] * g_conv[:, f, :]) + l2 * self.Wc[f, k]
            gbc[f] = g_conv[:, f, :].sum()

        # Adam update
        params = [self.Wc, self.bc, self.Wf, self.bf]
        grads  = [gWc, gbc, gWf, gbf]
        t = opt_state['t']
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = opt_state['m'][i], opt_state['v'][i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        opt_state['t'] += 1

    def get_params(self):
        return [self.Wc, self.bc, self.Wf, self.bf]

    def set_params(self, params):
        self.Wc, self.bc, self.Wf, self.bf = params

# ---- main ----
def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    n = X.shape[0]

    # per-position normalization (like label-linear)
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X - mean) / std

    # split last 20% for validation (file order)
    val_size = n // 5
    tr_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    Xtr, ytr = Xn[tr_idx], y[tr_idx]
    Xval, yval = Xn[val_idx], y[val_idx]

    # hyperparameter grid
    grid = {
        'F': [4, 8, 16],
        'K': [3, 5],
        'lr': [1e-3, 3e-3],
    }
    best_acc, best_cfg, best_params = -1, None, None
    rng = np.random.default_rng(1)

    for F, K, lr in itertools.product(grid['F'], grid['K'], grid['lr']):
        # deterministic init per config
        cfg_rng = np.random.default_rng(hash((F, K, lr)) & 0xffffffff)
        model = CNN1D(d, F, K, C, cfg_rng)
        opt_state = {
            't': 1,
            'm': [np.zeros_like(p) for p in model.get_params()],
            'v': [np.zeros_like(p) for p in model.get_params()],
        }
        epochs = min(100, math.ceil(600000 / len(tr_idx)))
        batch = 64
        l2 = 1e-4
        for _ in range(epochs):
            order = rng.permutation(len(tr_idx))
            for s in range(0, len(tr_idx), batch):
                idx = order[s:s+batch]
                logits, conv_out, pooled = model.forward(Xtr[idx])
                model.backward(Xtr[idx], ytr[idx], logits, conv_out, pooled, lr, l2, opt_state)
        # validation accuracy
        logits, _, _ = model.forward(Xval)
        pred = logits.argmax(axis=1)
        acc = (pred == yval).mean()
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, (F, K, lr), model.get_params()
        # free memory
        del model, opt_state

    # retrain on full data with best config
    F, K, lr = best_cfg
    model = CNN1D(d, F, K, C, rng)
    model.set_params(best_params)
    opt_state = {
        't': 1,
        'm': [np.zeros_like(p) for p in model.get_params()],
        'v': [np.zeros_like(p) for p in model.get_params()],
    }
    epochs = min(100, math.ceil(600000 / n))
    batch = 64
    l2 = 1e-4
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            logits, conv_out, pooled = model.forward(Xn[idx])
            model.backward(Xn[idx], y[idx], logits, conv_out, pooled, lr, l2, opt_state)

    # write weights.bin
    # magic: 0x434E4E31 ('CNN1' little-endian)
    # layout: magic, d, F, K, C, mean[d], std[d], Wc[F,K], bc[F], Wf[F,C], bf[C] (all float32)
    Wc, bc, Wf, bf = model.get_params()
    out = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d <= 0 || F <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    int L = d - K + 1;
    if (L <= 0) { fprintf(stderr, "kernel too large\n"); return 3; }

    size_t expected = 20 +
        (size_t)d * 4 * 2 +           // mean, std
        (size_t)F * K * 4 +           // Wc
        (size_t)F * 4 +               // bc
        (size_t)F * C * 4 +           // Wf
        (size_t)C * 4;                // bf
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std  = mean + d;
    const float *Wc   = std + d;
    const float *bc   = Wc + (size_t)F * K;
    const float *Wf   = bc + F;
    const float *bf   = Wf + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv = malloc((size_t)F * L * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++)
            xn[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = Wc + (size_t)f * K;
            float b = bc[f];
            for (int l = 0; l < L; l++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++)
                    sum += xn[l + kk] * w[kk];
                conv[f * L + l] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int l = 0; l < L; l++) sum += conv[f * L + l];
            pooled[f] = sum / L;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bf[c];
            for (int f = 0; f < F; f++)
                sum += pooled[f] * Wf[(size_t)f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```