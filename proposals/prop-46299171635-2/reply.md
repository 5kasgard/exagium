```hypothesis
Family: label-emb (per-position embeddings + optional hidden layer).
Why: The 16 context bytes are categorical; one-hot linear models ignore byte similarities.
Learned embeddings (dim D) compress each position to a dense vector, reducing parameters
(16*256*D + 16*D*C vs 4096*C) and capturing semantic similarity, which should improve
accuracy over label-linear while lowering inference cost (smaller matmul). If dev accuracy
does not exceed label-linear (0.3375) or inference ns/item is higher, the family fails.
```

```python
"""label-emb: per-position embeddings + optional 1-hidden-layer MLP for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Exports: magic 0x4C424D45, d, D, H, C; float32 embeddings[d][256][D], then either
  (H>0) W1[16*D][H], b1[H], W2[H][C], b2[C]  or  (H=0) Wout[16*D][C], bout[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split search
SEED = 1
D_CHOICES = [4, 8, 16]
H_CHOICES = [0, 16, 32]
LR_CHOICES = [1e-3, 3e-3]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS_TUNE = 20
MAX_EPOCHS_FULL = 100
SAMPLES_PER_EPOCH = 600000  # for epoch count heuristic

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, d, C, D, H, lr, epochs, rng):
    n = X.shape[0]
    # embeddings: list of d arrays (256, D)
    emb = [(rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / (256 + D))).astype(np.float32) for _ in range(d)]
    if H > 0:
        W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = emb + [W1, b1, W2, b2]
    else:
        Wout = (rng.uniform(-1, 1, (d * D, C)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
        bout = np.zeros(C, np.float32)
        params = emb + [Wout, bout]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            # embed each position
            emb_vecs = [e[xb[:, j]] for j, e in enumerate(emb)]  # list of (B, D)
            x = np.concatenate(emb_vecs, axis=1).astype(np.float32)  # (B, d*D)
            if H > 0:
                h = x @ W1 + b1
                h = np.maximum(h, 0)
                logits = h @ W2 + b2
            else:
                logits = x @ Wout + bout
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_out = (probs / len(yb)).astype(np.float32)  # (B, C)
            # backward
            grads = [np.zeros_like(p) for p in params]
            if H > 0:
                # grads for W2, b2
                grads[-2] = h.T @ grad_out + L2 * W2
                grads[-1] = grad_out.sum(axis=0)
                # grad for h
                grad_h = grad_out @ W2.T
                grad_h[h <= 0] = 0.0
                # grads for W1, b1
                grads[-4] = x.T @ grad_h + L2 * W1
                grads[-3] = grad_h.sum(axis=0)
                # grad for x (embedding concat)
                grad_x = grad_h @ W1.T
            else:
                grads[-2] = x.T @ grad_out + L2 * Wout
                grads[-1] = grad_out.sum(axis=0)
                grad_x = grad_out @ Wout.T
            # split grad_x into per-position embedding grads
            for j in range(d):
                g_emb = grad_x[:, j*D:(j+1)*D]
                # accumulate gradient for each byte value
                # using np.add.at for scatter-add
                np.add.at(grads[j], xb[:, j], g_emb)
                grads[j] += L2 * emb[j]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def evaluate(X, y, d, C, D, H, params):
    n = X.shape[0]
    emb = params[:d]
    correct = 0
    for i in range(n):
        xb = X[i]
        emb_vecs = [e[xb[j]] for j, e in enumerate(emb)]
        x = np.concatenate(emb_vecs)
        if H > 0:
            W1, b1, W2, b2 = params[d:]
            h = np.maximum(x @ W1 + b1, 0)
            logits = h @ W2 + b2
        else:
            Wout, bout = params[d:]
            logits = x @ Wout + bout
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # load all training data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n_all)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]
    # grid search on tuning split
    best_acc = -1.0
    best_params = None
    best_cfg = None
    rng_base = np.random.default_rng(SEED)
    for D in D_CHOICES:
        for H in H_CHOICES:
            for lr in LR_CHOICES:
                # deterministic seed per config
                seed = hash((D, H, lr)) & 0xFFFFFFFF
                rng = np.random.default_rng(seed)
                epochs = min(MAX_EPOCHS_TUNE, math.ceil(SAMPLES_PER_EPOCH / len(X_train)))
                params = train_model(X_train, y_train, d, C, D, H, lr, epochs, rng)
                acc = evaluate(X_tune, y_tune, d, C, D, H, params)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (D, H, lr)
                    best_params = params
    # retrain on full data with best config
    D, H, lr = best_cfg
    rng = np.random.default_rng(hash((D, H, lr, 42)) & 0xFFFFFFFF)
    epochs = min(MAX_EPOCHS_FULL, math.ceil(SAMPLES_PER_EPOCH / n_all))
    final_params = train_model(X_all, y_all, d, C, D, H, lr, epochs, rng)
    # pack weights
    # magic, d, D, H, C
    emb = final_params[:d]
    out_bytes = struct.pack("<5i", 0x4C424D45, d, D, H, C)
    for e in emb:
        out_bytes += e.astype("<f4").tobytes()
    if H > 0:
        W1, b1, W2, b2 = final_params[d:]
        out_bytes += W1.astype("<f4").tobytes()
        out_bytes += b1.astype("<f4").tobytes()
        out_bytes += W2.astype("<f4").tobytes()
        out_bytes += b2.astype("<f4").tobytes()
    else:
        Wout, bout = final_params[d:]
        out_bytes += Wout.astype("<f4").tobytes()
        out_bytes += bout.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: per-position embeddings + optional hidden layer.
   ./infer weights.bin in.rec N
   Each input record: 16 bytes. Output: one byte class index (0..64). */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    if (nw < 20 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || D > 256 || H < 0 || H > 256) {
        fprintf(stderr, "bad dimensions\n"); return 3;
    }
    long expected_emb = (long)d * 256 * D;
    long expected_rest = H > 0 ? (long)d * D * H + H + (long)H * C + C
                               : (long)d * D * C + C;
    if (nw != 20 + 4L * (expected_emb + expected_rest)) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 20 + 4L * (expected_emb + expected_rest));
        return 3;
    }
    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + expected_emb;
    const float *b1 = W1 + (H > 0 ? (long)d * D * H : 0);
    const float *W2 = b1 + (H > 0 ? H : 0);
    const float *b2 = W2 + (H > 0 ? (long)H * C : 0);
    const float *Wout = W1;  // same memory when H=0
    const float *bout = b1;  // same memory when H=0

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * D);
    float *hidden = H > 0 ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embed each position
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(concat + j * D, e, D * sizeof(float));
        }
        if (H > 0) {
            // hidden layer: ReLU(concat * W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int idx = 0; idx < d * D; idx++) sum += concat[idx] * W1[(long)idx * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // output layer: hidden * W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            // linear: concat * Wout + bout
            for (int c = 0; c < C; c++) {
                float sum = bout[c];
                for (int idx = 0; idx < d * D; idx++) sum += concat[idx] * Wout[(long)idx * C + c];
                logits[c] = sum;
            }
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(concat); free(hidden); free(logits);
    return 0;
}
```