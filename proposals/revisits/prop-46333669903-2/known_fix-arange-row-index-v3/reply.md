```hypothesis
Family: label-embed-mlp (per-position byte embeddings + one ReLU hidden layer).
Why: The linear one-hot model (label-linear) ignores interactions between positions. Embeddings reduce the 256 one-hot dimensions to a dense D-dimensional space per position, allowing the hidden layer to learn pairwise and higher-order interactions with far fewer parameters than a full one-hot hidden layer. This should capture the sequential structure of text better than a linear model while remaining much faster than GBDT.
Failure signal: If dev accuracy does not exceed 0.3375 (label-linear) after tuning on the last 20% of train.in, the family is not effective for this task.
```

```python
"""label-embed-mlp: per-position byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Tunes on last 20% of train.in (file order), then retrains on all data.
Weights format: magic 0x454D4245, int32 d, D, H, C; float32 embeddings[d][256][D], W1[d*D][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning (last 20% of train.in)
GRID = {
    "D": [16, 32],
    "H": [64, 128],
    "lr": [1e-3, 3e-3],
    "L2": [1e-4],
    "batch": [64],
    "epochs_tune": [30],
    "epochs_full": [50],
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_model(rng, d, D, H, C):
    # embeddings: d x 256 x D
    emb = (rng.uniform(-1, 1, (d, 256, D)) * math.sqrt(6.0 / (256 + D))).astype(np.float32)
    # W1: (d*D) x H
    W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2

def forward(emb, W1, b1, W2, b2, X, d, D, H, C):
    n = X.shape[0]
    # gather embeddings: n x d x D
    emb_seq = emb[np.arange(d), X.T].transpose(1, 0, 2)  # n x d x D
    concat = emb_seq.reshape(n, d * D)  # n x (d*D)
    hidden = np.maximum(concat @ W1 + b1, 0)  # n x H
    logits = hidden @ W2 + b2  # n x C
    return logits, hidden, concat

def softmax_cross_entropy_grad(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def evaluate(emb, W1, b1, W2, b2, X, y, d, D, H, C):
    logits, _, _ = forward(emb, W1, b1, W2, b2, X, d, D, H, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(emb, W1, b1, W2, b2, X_tr, y_tr, X_val, y_val, d, D, H, C, lr, L2, batch, epochs):
    n = X_tr.shape[0]
    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val = -1.0
    best_params = None
    for epoch in range(epochs):
        order = np.random.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, hidden, concat = forward(emb, W1, b1, W2, b2, xb, d, D, H, C)
            g_logits = softmax_cross_entropy_grad(logits, yb)  # batch x C
            # grad W2, b2
            g_W2 = hidden.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            # grad hidden
            g_hidden = g_logits @ W2.T
            g_hidden[hidden <= 0] = 0.0  # ReLU grad
            # grad W1, b1
            g_W1 = concat.T @ g_hidden + L2 * W1
            g_b1 = g_hidden.sum(axis=0)
            # grad concat -> grad embeddings
            g_concat = g_hidden @ W1.T  # batch x (d*D)
            g_concat = g_concat.reshape(len(idx), d, D)  # batch x d x D
            g_emb = np.zeros_like(emb)
            for j in range(d):
                # xb[:, j] are byte values
                np.add.at(g_emb[j], xb[:, j], g_concat[:, j, :])
            g_emb += L2 * emb
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(emb, W1, b1, W2, b2, X_val, y_val, d, D, H, C)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_overall = None
    best_score = -1.0
    best_cfg = None

    for D in GRID["D"]:
        for H in GRID["H"]:
            for lr in GRID["lr"]:
                for L2 in GRID["L2"]:
                    for batch in GRID["batch"]:
                        for epochs_tune in GRID["epochs_tune"]:
                            # deterministic per config
                            cfg_rng = np.random.default_rng(SEED + hash((D, H, lr, L2, batch)) % 2**32)
                            emb, W1, b1, W2, b2 = build_model(cfg_rng, d, D, H, C)
                            params, val_acc = train_model(emb, W1, b1, W2, b2, X_tr, y_tr, X_val, y_val,
                                                          d, D, H, C, lr, L2, batch, epochs_tune)
                            if val_acc > best_score:
                                best_score = val_acc
                                best_cfg = (D, H, lr, L2, batch)
                                best_params = params
    print(f"Best config: D={best_cfg[0]}, H={best_cfg[1]}, lr={best_cfg[2]}, L2={best_cfg[3]}, batch={best_cfg[4]}, val_acc={best_score:.4f}", file=sys.stderr)

    # Retrain on full data
    D, H, lr, L2, batch = best_cfg
    for epochs_full in GRID["epochs_full"]:
        cfg_rng = np.random.default_rng(SEED + 12345)
        emb, W1, b1, W2, b2 = build_model(cfg_rng, d, D, H, C)
        params, _ = train_model(emb, W1, b1, W2, b2, X, y, X_val, y_val, d, D, H, C, lr, L2, batch, epochs_full)
        best_params = params

    emb, W1, b1, W2, b2 = best_params
    # Pack weights
    magic = 0x454D4245  # 'EMBE'
    header = struct.pack("<5i", magic, d, D, H, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x454D4245, int32 d, D, H, C; float32 embeddings[d][256][D], W1[d*D][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4245) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected_floats = (long)d * 256 * D + (long)d * D * H + H + (long)H * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = (float *)malloc(sizeof(float) * d * D);
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);
    if (!concat || !hidden || !logits) { fprintf(stderr, "oom\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concat = embeddings for each position
        memset(concat, 0, sizeof(float) * d * D);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int dd = 0; dd < D; dd++) concat[j * D + dd] = e[dd];
        }
        // hidden = ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * D; idx++) sum += concat[idx] * W1[(long)idx * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```