```hypothesis
Family: label-posembed (positional embeddings + 1-hidden-layer MLP).
Why: Fixed 16-byte context benefits from position-specific embeddings (each position learns distinct character roles) and a modest hidden layer captures pairwise interactions. This is smaller and faster than a full transformer but richer than linear/ngram models.
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear.
```

```python
"""label-posembed: positional embeddings + 1-hidden-layer ReLU MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  int32 magic=0x50454D42, d=16, E=32, H=128, C=65
  float32 emb[d][C][E]      (16*65*32)
  float32 W1[d*E][H]        (512*128)
  float32 b1[H]
  float32 W2[H][C]
  float32 b2[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
EMB_DIM = 32
HIDDEN = 128
LR = 1e-3
L2 = 1e-4
BATCH = 128
EPOCHS = 12          # tuned on last 20% of train.in
VAL_FRAC = 0.2

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X_bytes = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # deterministic split: last 20% for validation
    val_size = int(n * VAL_FRAC)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, (d, C, EMB_DIM)) * math.sqrt(6.0 / C)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d*EMB_DIM, HIDDEN)) * math.sqrt(6.0 / (d*EMB_DIM))).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    flat = np.concatenate([p.ravel() for p in params])
    m = np.zeros_like(flat)
    v = np.zeros_like(flat)
    t = 0

    def unpack(flat_arr):
        out, pos = [], 0
        for shp in shapes:
            sz = int(np.prod(shp))
            out.append(flat_arr[pos:pos+sz].reshape(shp))
            pos += sz
        return out

    def forward(emb, W1, b1, W2, b2, Xb):
        # Xb: (batch, d) uint8
        batch = Xb.shape[0]
        # gather embeddings: (batch, d, E)
        e = emb[np.arange(d), Xb.T].transpose(1,0,2)   # (batch, d, E)
        h_in = e.reshape(batch, -1) @ W1 + b1          # (batch, H)
        h = np.maximum(h_in, 0, dtype=np.float32)
        logits = h @ W2 + b2                           # (batch, C)
        return logits, h, e

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient w.r.t logits
        batch = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        return probs / batch  # (batch, C)

    def train_step(Xb, yb):
        nonlocal flat, m, v, t
        emb, W1, b1, W2, b2 = unpack(flat)
        logits, h, e = forward(emb, W1, b1, W2, b2, Xb)
        g_logits = loss_grad(logits, yb)               # (batch, C)

        # grads
        g_W2 = h.T @ g_logits + L2 * W2
        g_b2 = g_logits.sum(axis=0)
        g_h = g_logits @ W2.T
        g_h[h <= 0] = 0.0
        g_W1 = e.reshape(Xb.shape[0], -1).T @ g_h + L2 * W1
        g_b1 = g_h.sum(axis=0)
        # embedding grads: (d, C, E)
        g_e = np.zeros_like(emb)
        g_h_flat = g_h.reshape(Xb.shape[0], d, EMB_DIM)
        for j in range(d):
            np.add.at(g_e[j], Xb[:, j], g_h_flat[:, j])

        grads = np.concatenate([g_e.ravel(), g_W1.ravel(), g_b1.ravel(), g_W2.ravel(), g_b2.ravel()])

        t += 1
        m = 0.9 * m + 0.1 * grads
        v = 0.999 * v + 0.001 * grads * grads
        m_hat = m / (1 - 0.9**t)
        v_hat = v / (1 - 0.999**t)
        flat -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    def evaluate(Xb, yb):
        emb, W1, b1, W2, b2 = unpack(flat)
        logits, _, _ = forward(emb, W1, b1, W2, b2, Xb)
        pred = logits.argmax(axis=1)
        return (pred == yb).mean()

    # training loop with validation monitoring
    best_val = -1.0
    best_flat = None
    for epoch in range(EPOCHS):
        order = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), BATCH):
            idx = train_idx[order[s:s+BATCH]]
            train_step(X_bytes[idx], y[idx])
        val_acc = evaluate(X_bytes[val_idx], y[val_idx])
        if val_acc > best_val:
            best_val = val_acc
            best_flat = flat.copy()

    # retrain on full data starting from best_flat
    flat = best_flat
    m.fill(0); v.fill(0); t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            train_step(X_bytes[idx], y[idx])

    # pack final weights
    emb, W1, b1, W2, b2 = unpack(flat)
    out = struct.pack("<5i", 0x50454D42, d, EMB_DIM, HIDDEN, C)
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
/* label-posembed inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights layout (little-endian):
 *   int32 magic=0x50454D42, d=16, E=32, H=128, C=65
 *   float emb[d][C][E]      (16*65*32)
 *   float W1[d*E][H]        (512*128)
 *   float b1[H]
 *   float W2[H][C]
 *   float b2[C] */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *out_len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | (uint32_t)buf[*pos+1]<<8 | (uint32_t)buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *out_len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t len) {
    unsigned char hdr[4] = {len & 255, (len>>8)&255, (len>>16)&255, (len>>24)&255};
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, len, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long wlen, ilen = 0;
    long N = atol(argv[3]);
    unsigned char *wbuf = slurp(argv[1], &wlen);
    unsigned char *ibuf = N ? slurp(argv[2], &ilen) : NULL;

    int32_t *hdr = (int32_t *)wbuf;
    if (wlen < 20 || hdr[0] != 0x50454D42) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], H = hdr[3], C = hdr[4];
    if (d != 16 || E != 32 || H != 128 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * C * E * 4
        + (size_t)d * E * H * 4
        + (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (wlen != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", wlen, expected); return 3; }

    float *p = (float *)(wbuf + 20);
    float *emb = p; p += d * C * E;
    float *W1 = p; p += d * E * H;
    float *b1 = p; p += H;
    float *W2 = p; p += H * C;
    float *b2 = p;

    float *hidden_in = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    long pos = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *rec = next_rec(ibuf, ilen, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "record %ld length %u != %d\n", i, k, d); return 3; }

        // gather embeddings into hidden_in (size d*E)
        for (int j = 0; j < d; j++) {
            const float *src = emb + (j * C + rec[j]) * E;
            float *dst = hidden_in + j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // hidden = ReLU(hidden_in @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            const float *w = W1 + h; // column-major? W1 is (d*E, H) row-major in Python, so W1[row*H + h]
            for (int row = 0; row < d*E; row++) sum += hidden_in[row] * w[row * H];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden @ W2 + b2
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

    free(wbuf); free(ibuf); free(hidden_in); free(hidden); free(logits);
    return 0;
}
```