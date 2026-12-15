```hypothesis
Family: label-emb (embedding-based linear model). Each of the 14 input bytes indexes a per-feature embedding vector (size E, chosen on the tuning split). The summed embeddings feed a linear output layer. This captures feature interactions implicitly and reduces dimensionality vs. one-hot, aiming to beat label-linear accuracy (0.8524) at similar or lower inference cost. Failure: if best E=4 yields ≤0.8524 on dev or inference cost exceeds label-linear.
```
```python
"""label-emb: embedding-based linear model for tabular classification.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes each of the 14 bytes via a learned embedding table (256 x E per feature).
Sums embeddings, then linear layer to 2 classes. Trains with Adam.
Hyperparameter E (embedding size) chosen on last 20% of train.in (tuning split).
Weights format: magic 0x454D424C, d, E, C, embeddings[d][256][E] (float32), W_out[E][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CANDIDATE_E = [4, 8, 16, 32]  # embedding sizes to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_eval(X, y, d, C, E, rng, n_train, n_tune):
    """Train on first n_train, evaluate on next n_tune. Return (accuracy, params)."""
    # params: embeddings (d, 256, E), W_out (E, C), b_out (C)
    scale = math.sqrt(6.0 / (256 * E))
    emb = (rng.uniform(-1, 1, (d, 256, E)) * scale).astype(np.float32)
    W_out = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / E)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [emb, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    X_tr, y_tr = X[:n_train], y[:n_train]
    X_tu, y_tu = X[n_train:n_train+n_tune], y[n_train:n_train+n_tune]

    n = n_train
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            # forward
            # gather embeddings: (B, d, E)
            emb_batch = np.stack([emb[j][xb[:, j]] for j in range(d)], axis=1)
            h = emb_batch.sum(axis=1)  # (B, E)
            logits = h @ W_out + b_out  # (B, C)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            g = (probs / len(yb)).astype(np.float32)  # (B, C)
            # gradients
            grad_W_out = h.T @ g + L2 * W_out
            grad_b_out = g.sum(axis=0)
            grad_h = g @ W_out.T  # (B, E)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_h)
            grad_emb += L2 * emb
            grads = [grad_emb, grad_W_out, grad_b_out]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # evaluate on tuning split
    emb_batch = np.stack([emb[j][X_tu[:, j]] for j in range(d)], axis=1)
    h = emb_batch.sum(axis=1)
    logits = h @ W_out + b_out
    pred = logits.argmax(axis=1)
    acc = (pred == y_tu).mean()
    return acc, (emb, W_out, b_out)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    n_tune = n // 5
    n_train = n - n_tune

    rng = np.random.default_rng(SEED)
    best_E, best_acc, best_params = None, -1.0, None
    for E in CANDIDATE_E:
        acc, params = train_eval(X, y, d, C, E, rng, n_train, n_tune)
        if acc > best_acc:
            best_acc, best_E, best_params = acc, E, params
    # retrain on all data with best_E
    rng = np.random.default_rng(SEED)
    _, final_params = train_eval(X, y, d, C, best_E, rng, n, 0)
    emb, W_out, b_out = final_params

    # write weights.bin
    magic = 0x454D424C  # "EMBL"
    out = struct.pack("<4i", magic, d, best_E, C)
    out += emb.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (one per feature). Output: 1 byte class index (0 or 1).
 * Weights format: magic 0x454D424C, int32 d, E, C; float32 emb[d][256][E], W_out[E][C], b_out[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (d != 14 || C != 2 || E <= 0 || E > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * E + (long)E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W_out = emb + (long)d * 256 * E;
    const float *b_out = W_out + (long)E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * E);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int e = 0; e < E; e++) h[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *eptr = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) h[e] += eptr[e];
        }
        for (int c = 0; c < C; c++) scores[c] = b_out[c];
        for (int e = 0; e < E; e++) {
            float he = h[e];
            for (int c = 0; c < C; c++) scores[c] += he * W_out[(long)e * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```