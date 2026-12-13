```hypothesis
Family: label-nlm (neural language model with shared embeddings). A small feedforward network that maps each of the 16 context bytes to a learned embedding, concatenates them, passes through one ReLU hidden layer, and predicts the next character. This captures sequential dependencies better than n-grams and is faster than tree ensembles. It should beat label-kn (0.5157) on dev accuracy; if it does not, or if CPU cost exceeds label-gbdt, the hypothesis fails.
```
```python
"""label-nlm: neural language model with shared embeddings for 16-byte context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: byte->class mapping (256), embedding (65 x E), concat (16*E), hidden ReLU (H), output (65).
Hyperparameters (E, H) chosen on last 20% of train.in (tuning split), then retrained on all data.
Weights format: magic 0x4E4C4D01, d=16, E, H, C=65; uint8 map[256]; float32 emb[65*E], W1[16*E*H], b1[H], W2[H*65], b2[65]."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS_TUNE, EPOCHS_FULL = 1e-3, 1e-5, 128, 5, 30
EMB_GRID = [8, 16]
HID_GRID = [32, 64, 128]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_map(class_chars):
    m = np.full(256, 65, dtype=np.uint8)  # 65 = unknown
    for idx, ch in enumerate(class_chars):
        b = ch.encode('utf-8')
        if len(b) == 1:
            m[b[0]] = idx
    return m

def to_indices(seq_bytes, byte_map):
    return np.array([byte_map[b] for b in seq_bytes], dtype=np.int32)

def softmax_cross_entropy_grad(logits, targets):
    # logits: (B, C), targets: (B,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(targets)), targets] -= 1.0
    return probs / len(targets)

def train_model(X_idx, y, E, H, C, epochs, rng):
    # X_idx: (N, 16) class indices, y: (N,) class indices
    N, d = X_idx.shape
    # init
    emb = (rng.normal(0, 0.01, (C, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for ep in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_idx = X_idx[idx]          # (B, 16)
            yy = y[idx]                 # (B,)
            # forward
            x_emb = emb[x_idx].reshape(len(idx), -1)  # (B, 16*E)
            h = x_emb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # loss grad
            g_logits = softmax_cross_entropy_grad(logits, yy)  # (B, C)
            # backward
            g_W2 = h_relu.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(0)
            g_h_relu = g_logits @ W2.T
            g_h = g_h_relu * (h > 0)
            g_W1 = x_emb.T @ g_h + L2 * W1
            g_b1 = g_h.sum(0)
            g_x_emb = g_h @ W1.T
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, x_idx.ravel(), g_x_emb.ravel().reshape(-1, E))
            g_emb += L2 * emb
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def eval_acc(X_idx, y, params):
    emb, W1, b1, W2, b2 = params
    x_emb = emb[X_idx].reshape(len(X_idx), -1)
    h = np.maximum(x_emb @ W1 + b1, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    class_chars = card["class_chars"]
    byte_map = build_map(class_chars)
    X_raw = records(sys.argv[2])
    y_raw = records(sys.argv[3])
    N = len(X_raw)
    assert len(y_raw) == N and all(len(x) == d for x in X_raw) and all(len(y) == 1 for y in y_raw)
    X_idx = np.array([to_indices(x, byte_map) for x in X_raw], dtype=np.int32)
    y = np.array([byte_map[y_raw[i][0]] for i in range(N)], dtype=np.int32)
    # split tuning (last 20%)
    split = int(N * 0.8)
    X_tr, X_tune = X_idx[:split], X_idx[split:]
    y_tr, y_tune = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_E, best_H = -1, None, None, None
    for E in EMB_GRID:
        for H in HID_GRID:
            params = train_model(X_tr, y_tr, E, H, C, EPOCHS_TUNE, rng)
            acc = eval_acc(X_tune, y_tune, params)
            if acc > best_acc:
                best_acc, best_params, best_E, best_H = acc, params, E, H
    # retrain on all data
    final_params = train_model(X_idx, y, best_E, best_H, C, EPOCHS_FULL, rng)
    emb, W1, b1, W2, b2 = final_params
    # write weights
    magic = 0x4E4C4D01
    header = struct.pack("<5I", magic, d, best_E, best_H, C)
    map_bytes = byte_map.tobytes()
    emb_bytes = emb.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    with open(sys.argv[4], "wb") as f:
        f.write(header + map_bytes + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes)

if __name__ == "__main__":
    main()
```
```c
/* label-nlm inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0..64). */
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x4E4C4D01) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t map_off = 20;
    size_t emb_off = map_off + 256;
    size_t W1_off = emb_off + 65 * E * sizeof(float);
    size_t b1_off = W1_off + d * E * H * sizeof(float);
    size_t W2_off = b1_off + H * sizeof(float);
    size_t b2_off = W2_off + H * C * sizeof(float);
    if (nw != b2_off + C * sizeof(float)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *byte_map = wb + map_off;
    const float *emb = (const float *)(wb + emb_off);
    const float *W1 = (const float *)(wb + W1_off);
    const float *b1 = (const float *)(wb + b1_off);
    const float *W2 = (const float *)(wb + W2_off);
    const float *b2 = (const float *)(wb + b2_off);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        for (int j = 0; j < d; j++) {
            int idx = byte_map[xi[j]];
            if (idx >= 65) idx = 65; // unknown -> last row (zero)
            const float *e = emb + idx * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }
        // hidden layer: ReLU(x_emb * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int w = 0; w < d * E; w++) sum += x_emb[w] * W1[w * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output logits
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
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