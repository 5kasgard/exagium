```hypothesis
Family: label-emb (embedding MLP). Learned embeddings for 8 categorical features (size E) + z-scored 6 ordinal features feed a single ReLU hidden layer (H units) then softmax. Embeddings capture interactions more efficiently than one-hot (label-mlp16), non-linearity beats label-linear. Grid search (E in {4,8}, H in {16,32,64}) on last 20% tuning split selects best config, then full retrain. Expect >0.855 accuracy at <1500 Ir/item. Fails if dev acc <= 0.8524 or Ir/item > 2000.
```
```python
"""label-emb: Embedding MLP for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Grid search on tuning split (last 20% of train.in), then train on all.
Exports: magic, d, H, C, E; is_cat[d]; ordinal_mean[d], ordinal_std[d];
embed[d][256][E]; W1[input_dim][H], b1[H]; W2[H][C], b2[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
SAMPLES, MAX_EPOCHS = 600000, 100
# Grid search space
E_CANDIDATES = [4, 8]
H_CANDIDATES = [16, 32, 64]
TUNE_FRAC = 0.2  # last 20%

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encoding(card, X, is_cat, E):
    """Return (Z, enc_info) where Z is float32 [n, input_dim], enc_info holds params for export."""
    d = X.shape[1]
    enc_info = []
    parts = []
    input_dim = 0
    for j in range(d):
        if is_cat[j]:
            # Embedding: 256 x E, initialized small random
            rng = np.random.default_rng(SEED + j + 1000)
            emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
            # For training, we need to map each category to its embedding row
            # We'll do the lookup during forward pass; here we store the table
            enc_info.append(('cat', emb))
            parts.append(X[:, j])  # keep indices for now
            input_dim += E
        else:
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            # Normalize to z-score
            norm = ((v - mu) / sd).astype(np.float32)
            enc_info.append(('ord', np.array(mu, np.float32), np.array(sd, np.float32)))
            parts.append(norm[:, None])
            input_dim += 1
    return input_dim, enc_info, parts

def forward(Z_parts, enc_info, params, H, C, is_cat, E):
    """Compute logits from list of parts (each [n, dim_j]) and parameters."""
    n = Z_parts[0].shape[0]
    input_dim = sum(p.shape[1] for p in Z_parts)
    W1, b1 = params[0], params[1]
    if H:
        W2, b2 = params[2], params[3]
    # Concatenate parts
    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)  # [n, input_dim]
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    if H:
        logits = h @ W2 + b2
    else:
        logits = a
    return logits

def sg(logits, y):
    """Softmax gradient: (P - Y) / n."""
    n = logits.shape[0]
    S = logits - logits.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    P[np.arange(n), y] -= 1.0
    return (P / n).astype(np.float32)

def train_step(Z_parts, enc_info, params, state, y, H, C, LR, L2, t, is_cat, E):
    """One minibatch Adam step."""
    n = Z_parts[0].shape[0]
    input_dim = sum(p.shape[1] for p in Z_parts)
    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
    W1, b1 = params[0], params[1]
    if H:
        W2, b2 = params[2], params[3]
    # Forward
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    if H:
        logits = h @ W2 + b2
    else:
        logits = a
    g = sg(logits, y)  # [n, C]
    # Backward
    if H:
        gh = g @ W2.T * (a > 0)  # [n, H]
        grad_W1 = Z.T @ gh + L2 * W1
        grad_b1 = gh.sum(0)
        grad_W2 = h.T @ g + L2 * W2
        grad_b2 = g.sum(0)
        grads = [grad_W1, grad_b1, grad_W2, grad_b2]
    else:
        grad_W1 = Z.T @ g + L2 * W1
        grad_b1 = g.sum(0)
        grads = [grad_W1, grad_b1]
    # Adam update
    t += 1
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * gr
        v *= 0.999; v += 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return t

def evaluate(Z_parts, enc_info, params, H, C, y, is_cat, E):
    logits = forward(Z_parts, enc_info, params, H, C, is_cat, E)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    types = card["input"]["types"]
    is_cat = np.array([1 if t == "categorical" else 0 for t in types], dtype=np.uint8)
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(n * (1 - TUNE_FRAC))
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    # Grid search
    best_acc = -1.0
    best_E = E_CANDIDATES[0]
    best_H = H_CANDIDATES[0]
    best_enc_info = None
    best_params = None
    print(f"Grid search on {len(X_tune)} tuning samples...", file=sys.stderr)
    for E in E_CANDIDATES:
        for H in H_CANDIDATES:
            # Build encoding on train split
            input_dim, enc_info, train_parts = build_encoding(card, X_train, is_cat, E)
            # Build parts for tune (using same enc_info)
            tune_parts = []
            for j in range(d):
                if is_cat[j]:
                    tune_parts.append(X_tune[:, j])  # indices
                else:
                    mu, sd = enc_info[j][1], enc_info[j][2]
                    tune_parts.append(((X_tune[:, j].astype(np.float32) - mu) / sd)[:, None])
            # Initialize params
            rng = np.random.default_rng(SEED)
            if H:
                W1 = (rng.uniform(-1, 1, (input_dim, H)) * math.sqrt(6.0 / input_dim)).astype(np.float32)
                b1 = np.zeros(H, np.float32)
                W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
                b2 = np.zeros(C, np.float32)
                params = [W1, b1, W2, b2]
            else:
                W1 = np.zeros((input_dim, C), np.float32)
                b1 = np.zeros(C, np.float32)
                params = [W1, b1]
            state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
            # Quick training for selection (fewer epochs)
            max_epochs_sel = min(15, math.ceil(SAMPLES / len(X_train)))
            t = 0
            for _ in range(max_epochs_sel):
                order = rng.permutation(len(X_train))
                for s in range(0, len(X_train), BATCH):
                    idx = order[s:s + BATCH]
                    batch_parts = [p[idx] for p in train_parts]
                    t = train_step(batch_parts, enc_info, params, state, y_train[idx], H, C, LR, L2, t, is_cat, E)
            # Evaluate on tune
            acc = evaluate(tune_parts, enc_info, params, H, C, y_tune, is_cat, E)
            print(f"  E={E} H={H}: tune acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc = acc
                best_E = E
                best_H = H
                best_enc_info = enc_info
    print(f"Best: E={best_E} H={best_H} acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data with best config
    E, H = best_E, best_H
    input_dim, enc_info, train_parts = build_encoding(card, X, is_cat, E)
    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (input_dim, H)) * math.sqrt(6.0 / input_dim)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((input_dim, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            batch_parts = [p[idx] for p in train_parts]
            t = train_step(batch_parts, enc_info, params, state, y[idx], H, C, LR, L2, t, is_cat, E)
    # Export weights
    # Build final Z_parts for full data to compute input_dim (already have)
    # Prepare export arrays
    # ordinal_mean[d], ordinal_std[d]
    ord_mean = np.zeros(d, np.float32)
    ord_std = np.ones(d, np.float32)
    # embed[d][256][E]
    embed = np.zeros((d, 256, E), np.float32)
    for j in range(d):
        if is_cat[j]:
            embed[j] = enc_info[j][1]
        else:
            ord_mean[j] = enc_info[j][1]
            ord_std[j] = enc_info[j][2]
    # Flatten embed to (d*256*E)
    # Pack
    magic = 0x454D4244  # 'EMBD'
    header = struct.pack("<5i", magic, d, H, C, E)
    is_cat_bytes = is_cat.tobytes()
    ord_mean_bytes = ord_mean.astype("<f4").tobytes()
    ord_std_bytes = ord_std.astype("<f4").tobytes()
    embed_bytes = embed.astype("<f4").tobytes()
    W1_bytes = params[0].astype("<f4").tobytes()
    b1_bytes = params[1].astype("<f4").tobytes()
    out = header + is_cat_bytes + ord_mean_bytes + ord_std_bytes + embed_bytes + W1_bytes + b1_bytes
    if H:
        W2_bytes = params[2].astype("<f4").tobytes()
        b2_bytes = params[3].astype("<f4").tobytes()
        out += W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (categorical=category index, ordinal=quantile bin).
 * Weights: magic, d, H, C, E; is_cat[d]; ord_mean[d], ord_std[d]; embed[d][256][E];
 * W1[input_dim][H], b1[H]; if H: W2[H][C], b2[C]. All float32 LE. */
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
    if (hd[0] != 0x454D4244) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], E = hd[4];
    if (d <= 0 || d > 256 || C <= 0 || C > 256 || E <= 0 || E > 64 || H < 0 || H > 1024) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    size_t offset = 20;
    uint8_t *is_cat = (uint8_t *)(wb + offset); offset += d;
    float *ord_mean = (float *)(wb + offset); offset += d * 4;
    float *ord_std = (float *)(wb + offset); offset += d * 4;
    float *embed = (float *)(wb + offset); offset += (size_t)d * 256 * E * 4;
    // Compute input_dim
    int input_dim = 0;
    for (int j = 0; j < d; j++) input_dim += is_cat[j] ? E : 1;
    float *W1 = (float *)(wb + offset); offset += (size_t)input_dim * H * 4;
    float *b1 = (float *)(wb + offset); offset += H * 4;
    float *W2 = NULL, *b2 = NULL;
    if (H) {
        W2 = (float *)(wb + offset); offset += (size_t)H * C * 4;
        b2 = (float *)(wb + offset); offset += C * 4;
    }
    if (offset != (size_t)nw) { fprintf(stderr, "bad weights size %zu != %ld\n", offset, nw); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Buffers
    float *hidden_in = malloc(sizeof(float) * input_dim);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Build hidden_in
        int idx = 0;
        for (int j = 0; j < d; j++) {
            if (is_cat[j]) {
                const float *emb_row = embed + ((size_t)j * 256 + xi[j]) * E;
                for (int e = 0; e < E; e++) hidden_in[idx++] = emb_row[e];
            } else {
                hidden_in[idx++] = (xi[j] - ord_mean[j]) / ord_std[j];
            }
        }
        // Layer 1: hidden_in[input_dim] * W1[input_dim][H] + b1 -> hidden[H] (ReLU)
        if (H) {
            for (int h = 0; h < H; h++) {
                float acc = b1[h];
                for (int ii = 0; ii < input_dim; ii++) acc += hidden_in[ii] * W1[(size_t)ii * H + h];
                hidden[h] = acc > 0.0f ? acc : 0.0f;
            }
            // Layer 2: hidden[H] * W2[H][C] + b2 -> scores[C]
            for (int c = 0; c < C; c++) {
                float acc = b2[c];
                for (int h = 0; h < H; h++) acc += hidden[h] * W2[(size_t)h * C + c];
                scores[c] = acc;
            }
        } else {
            // Linear: hidden_in * W1 + b1 -> scores (W1 is [input_dim][C], b1[C])
            for (int c = 0; c < C; c++) {
                float acc = b1[c];
                for (int ii = 0; ii < input_dim; ii++) acc += hidden_in[ii] * W1[(size_t)ii * C + c];
                scores[c] = acc;
            }
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```