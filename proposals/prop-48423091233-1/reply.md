```hypothesis
We propose label-sembed: a shared-embedding neural n-gram that learns one 256×E byte embedding matrix reused across all 16 context positions, followed by a single ReLU layer (size H) and a linear output layer. Sharing embeddings drastically reduces parameters vs. position-specific one-hot models (label-linear, label-mlp16) and captures positional invariance of character patterns, which is crucial for the small tinyshakespeare training set (24k examples). The model is tuned on the last 20% of train.in (emb_dim ∈ {8,16,32}, H ∈ {0,64,128}) and retrained on all data. If dev accuracy ≤ 0.5157 (label-kn), the hypothesis fails.
```

```python
"""label-sembed: shared byte embedding + optional ReLU layer for next-char prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x454D4245 ('EMBE'), version=1, d=16, E, H, C=65
  float32 emb[256*E]
  if H>0: float32 W1[(d*E)*H], b1[H], W2[H*C], b2[C]
  else:   float32 W[(d*E)*C], b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
EMB_GRID = [8, 16, 32]
HID_GRID = [0, 64, 128]   # 0 = linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_grad(logits, targets):
    """logits: (B, C), targets: (B,) -> gradient (B, C)"""
    maxv = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - maxv)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(targets)), targets] -= 1.0
    return probs / len(targets)


def evaluate(Z, y, params, H, C):
    """Z: (n, d*E), y: (n,) -> accuracy"""
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W, b = params
        logits = Z @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_split(Ztr, ytr, Zva, yva, E, H, C, rng):
    """Train on Ztr, return (params, val_acc)."""
    dE = Ztr.shape[1]
    if H:
        W1 = (rng.uniform(-1, 1, (dE, H)) * math.sqrt(6.0 / dE)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W = np.zeros((dE, C), np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = len(Ztr)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Ztr[idx], ytr[idx]
            if H:
                W1, b1, W2, b2 = params
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
                g = softmax_grad(logits, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [
                    z.T @ gh + L2 * W1,
                    gh.sum(0),
                    h.T @ g + L2 * W2,
                    g.sum(0)
                ]
            else:
                W, b = params
                logits = z @ W + b
                g = softmax_grad(logits, yy)
                grads = [
                    z.T @ g + L2 * W,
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
    val_acc = evaluate(Zva, yva, params, H, C)
    return params, val_acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    Xtr, Xva = X[:split], X[split:]
    ytr, yva = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None
    best_params = None

    for E in EMB_GRID:
        # shared embedding matrix
        emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
        Ztr = emb[Xtr].reshape(len(Xtr), -1).astype(np.float32)
        Zva = emb[Xva].reshape(len(Xva), -1).astype(np.float32)
        for H in HID_GRID:
            params, acc = train_split(Ztr, ytr, Zva, yva, E, H, C, rng)
            if acc > best_acc:
                best_acc = acc
                best_cfg = (E, H)
                best_params = params
                best_emb = emb.copy()

    # retrain on all data with best config
    E, H = best_cfg
    rng = np.random.default_rng(SEED)
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    Zall = emb[X].reshape(n, -1).astype(np.float32)
    params, _ = train_split(Zall, y, Zall, y, E, H, C, rng)  # validation on same, just to retrain

    # pack weights
    # header: magic, version, d, E, H, C
    header = struct.pack("<6i", 0x454D4245, 1, d, E, H, C)
    out = header + best_emb.astype("<f4").tobytes()
    if H:
        W1, b1, W2, b2 = params
        out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    else:
        W, b = params
        out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sembed inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte class index (0..64). */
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
    if (nw < 24 || hd[0] != 0x454D4245 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[2], E = hd[3], H = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || H < 0 || C <= 0) { fprintf(stderr, "bad header values\n"); return 3; }

    size_t emb_sz = 256 * E;
    size_t param_sz = H ? (size_t)d * E * H + H + (size_t)H * C + C : (size_t)d * E * C + C;
    if (nw != 24 + (long)(4 * (emb_sz + param_sz))) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + emb_sz;
    const float *b1 = W1 + (H ? (size_t)d * E * H : 0);
    const float *W2 = b1 + (H ? H : 0);
    const float *b2 = W2 + (H ? (size_t)H * C : 0);
    const float *W  = W1;  // when H==0, W1 points to W
    const float *b  = b1;  // when H==0, b1 points to b

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }

        if (H) {
            // hidden = ReLU(concat @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int k = 0; k < d * E; k++) sum += concat[k] * W1[k * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = concat @ W + b
            for (int c = 0; c < C; c++) {
                float sum = b[c];
                for (int k = 0; k < d * E; k++) sum += concat[k] * W[k * C + c];
                logits[c] = sum;
            }
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```