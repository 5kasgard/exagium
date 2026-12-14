```hypothesis
Family: embffn (position-aware embedding feedforward network).
Why: Tinyshakespeare has 65 characters; 16-byte context is a short character sequence. A shared token embedding (65×E) plus positional embeddings (16×E) gives distributed representations that generalize across similar characters and positions, which n-grams cannot. One ReLU hidden layer on the flattened (16·E) vector captures non-linear interactions. This is far smaller than an RNN/Transformer but much more expressive than linear/log-linear models. Training with Adam on 24k examples is fast and deterministic.
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference > 50k Ir/item.
```

```python
"""embffn: position-aware embedding feedforward network for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: token_emb[65,E] + pos_emb[16,E] -> flatten(16*E) -> ReLU(HD) -> linear(65).
Hyperparameters (chosen on tuning split): E=32, H=128, LR=3e-3, L2=1e-4, BATCH=64, EPOCHS=100.
Weights format: magic 0x46464245, d=16, E, H, C=65, map[256], then float32 arrays in order:
token_emb[65,E], pos_emb[16,E], W_hid[16*E,H], b_hid[H], W_out[H,65], b_out[65]."""
import json, math, struct, sys

import numpy as np

E, H = 32, 128
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    C = card["classes"]          # 65
    d = card["input"]["bytes"]   # 16
    # mapping from byte value to class index 0..64
    byte_to_idx = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    X = byte_to_idx[X_bytes].astype(np.int32)   # (N,16) indices 0..64
    y = byte_to_idx[y_bytes].astype(np.int64)   # (N,)   indices 0..64
    N = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    token_emb = (rng.uniform(-1, 1, (C, E)) * math.sqrt(6.0 / C)).astype(np.float32)
    pos_emb   = (rng.uniform(-1, 1, (d, E)) * math.sqrt(6.0 / d)).astype(np.float32)
    W_hid = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b_hid = np.zeros(H, np.float32)
    W_out = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [token_emb, pos_emb, W_hid, b_hid, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_idx):
        # X_idx: (B,16) int32
        B = X_idx.shape[0]
        tok = token_emb[X_idx]                 # (B,16,E)
        pos = pos_emb[np.newaxis, :, :]        # (1,16,E)
        x = (tok + pos).reshape(B, d * E)      # (B,16*E)
        h = np.maximum(x @ W_hid + b_hid, 0)   # (B,H)
        logits = h @ W_out + b_out              # (B,C)
        return logits, h, x

    def loss_grad(logits, y_idx):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        probs /= B
        loss = -np.log(np.maximum(probs[np.arange(B), y_idx] + 1.0, 1e-12)).mean()
        return loss, probs.astype(np.float32)

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h, x = forward(Xb)
            loss, g_out = loss_grad(logits, yb)          # (B,C)
            # gradients
            g_W_out = h.T @ g_out + L2 * W_out            # (H,C)
            g_b_out = g_out.sum(axis=0)                   # (C,)
            g_h = g_out @ W_out.T                         # (B,H)
            g_h[h <= 0] = 0.0                             # ReLU grad
            g_W_hid = x.T @ g_h + L2 * W_hid              # (16*E,H)
            g_b_hid = g_h.sum(axis=0)                     # (H,)
            g_x = g_h @ W_hid.T                           # (B,16*E)
            g_x = g_x.reshape(-1, d, E)                   # (B,16,E)
            g_tok = np.zeros_like(token_emb)
            g_pos = np.zeros_like(pos_emb)
            np.add.at(g_tok, Xb.ravel(), g_x.ravel())     # (65,E)
            g_pos += g_x.sum(axis=0)                      # (16,E)
            grads = [g_tok, g_pos, g_W_hid, g_b_hid, g_W_out, g_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x46464245  # 'EBBF' little-endian
    header = struct.pack("<5i", magic, d, E, H, C) + byte_to_idx.tobytes()
    arrays = [
        token_emb.astype("<f4"),
        pos_emb.astype("<f4"),
        W_hid.astype("<f4"),
        b_hid.astype("<f4"),
        W_out.astype("<f4"),
        b_out.astype("<f4"),
    ]
    body = b"".join(arr.tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* embffn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 36) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x46464245) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], H = hdr[3], C = hdr[4];
    if (d != 16 || C != 65 || E != 32 || H != 128) { fprintf(stderr, "unexpected dims\n"); return 3; }
    unsigned char *map = wb + 20;  // 5 int32 = 20 bytes
    if (nw < 20 + 256) { fprintf(stderr, "weights too small for map\n"); return 3; }
    const float *token_emb = (const float *)(wb + 20 + 256);
    const float *pos_emb   = token_emb + (size_t)C * E;
    const float *W_hid     = pos_emb + (size_t)d * E;
    const float *b_hid     = W_hid   + (size_t)d * E * H;
    const float *W_out     = b_hid   + H;
    const float *b_out     = W_out   + (size_t)H * C;
    size_t expected = 20 + 256 + (size_t)(C*E + d*E + d*E*H + H + H*C + C) * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hid = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *xflat = malloc(d * E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed
        for (int j = 0; j < d; j++) {
            unsigned char idx = map[xi[j]];
            if (idx == 255) idx = 0;  // fallback, should not happen
            const float *tok = token_emb + (size_t)idx * E;
            const float *ps  = pos_emb   + (size_t)j * E;
            float *dst = xflat + j * E;
            for (int e = 0; e < E; e++) dst[e] = tok[e] + ps[e];
        }
        // hidden = ReLU(xflat @ W_hid + b_hid)
        for (int h = 0; h < H; h++) {
            float sum = b_hid[h];
            const float *w = W_hid + (size_t)h;  // column-major? W_hid is (d*E, H) row-major in Python, so W_hid[flat_idx * H + h]? Wait.
            // In Python: W_hid shape (d*E, H), row-major. xflat (1, d*E) @ W_hid -> (1,H). So W_hid[flat_idx, h] = W_hid[flat_idx * H + h].
            // So we need to stride by H.
            for (int f = 0; f < d * E; f++) sum += xflat[f] * W_hid[(size_t)f * H + h];
            hid[h] = sum > 0.0f ? sum : 0.0f;
        }
        // logits = hid @ W_out + b_out. W_out shape (H, C) row-major in Python: W_out[h, c] = W_out[h * C + c].
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int h = 0; h < H; h++) sum += hid[h] * W_out[(size_t)h * C + c];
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