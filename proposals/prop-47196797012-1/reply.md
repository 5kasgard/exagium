```hypothesis
Family: label-gru (character-level GRU with shared embeddings). The task is next-character prediction from 16 bytes of context, which is a sequential language modeling problem. A GRU can capture sequential dependencies better than n-grams or position-independent models. With a small embedding size (32) and hidden size (64), the model has ~25k parameters, trains quickly on 24k examples, and inference is fast (few matrix-vector multiplies per step). If dev accuracy does not exceed 0.5157 (label-kn), the family fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding dimension
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20
CLIP = 1.0      # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def dsigmoid(y):
    return y * (1.0 - y)

def dtanh(y):
    return 1.0 - y * y

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Read all training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Use last 20% as tuning split for early stopping / hyperparam selection (fixed order)
    split = int(0.8 * n)
    X_tr, y_tr = X_bytes[:split], y[:split]
    X_tune, y_tune = X_bytes[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x E
    emb = (rng.normal(0, 1/math.sqrt(E), (256, E))).astype(np.float32)
    # GRU weights: W_z, W_r, W_h each (E+H) x H
    Wz = (rng.normal(0, math.sqrt(2/(E+H)), (E+H, H))).astype(np.float32)
    Wr = (rng.normal(0, math.sqrt(2/(E+H)), (E+H, H))).astype(np.float32)
    Wh = (rng.normal(0, math.sqrt(2/(E+H)), (E+H, H))).astype(np.float32)
    bz = np.zeros(H, np.float32)
    br = np.zeros(H, np.float32)
    bh = np.zeros(H, np.float32)
    # Output layer: V (H x C), c (C)
    V = (rng.normal(0, math.sqrt(2/H), (H, C))).astype(np.float32)
    c = np.zeros(C, np.float32)

    params = [emb, Wz, Wr, Wh, bz, br, bh, V, c]
    param_names = ['emb', 'Wz', 'Wr', 'Wh', 'bz', 'br', 'bh', 'V', 'c']

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward_batch(Xb, h0=None):
        """Xb: (B, d) uint8. Returns logits (B, C), and cache for backward."""
        B = Xb.shape[0]
        h = np.zeros((B, H), np.float32) if h0 is None else h0.copy()
        # Cache for backward: store x, h_prev, z, r, h_tilde, h at each step
        cache = []
        for step in range(d):
            x = emb[Xb[:, step]]          # (B, E)
            concat = np.concatenate([x, h], axis=1)   # (B, E+H)
            z = sigmoid(concat @ Wz + bz)
            r = sigmoid(concat @ Wr + br)
            concat_r = np.concatenate([x, r * h], axis=1)
            h_tilde = np.tanh(concat_r @ Wh + bh)
            h_new = (1 - z) * h + z * h_tilde
            cache.append((x, h, z, r, h_tilde, concat, concat_r))
            h = h_new
        logits = h @ V + c                # (B, C)
        return logits, cache, h

    def loss_and_grad(Xb, yb):
        B = Xb.shape[0]
        logits, cache, h_final = forward_batch(Xb)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        # Gradient on logits
        dlogits = probs.copy()
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B

        # Initialize parameter gradients
        grads = [np.zeros_like(p) for p in params]
        dV, dc = grads[7], grads[8]
        dV[:] = h_final.T @ dlogits
        dc[:] = dlogits.sum(axis=0)

        # Backprop through GRU
        dh_next = dlogits @ V.T           # (B, H)
        demb = grads[0]
        dWz, dWr, dWh = grads[1], grads[2], grads[3]
        dbz, dbr, dbh = grads[4], grads[5], grads[6]

        for step in reversed(range(d)):
            x, h_prev, z, r, h_tilde, concat, concat_r = cache[step]
            # dh_new = dh_next
            dh = dh_next
            # h_new = (1-z)*h_prev + z*h_tilde
            dz = dh * (h_tilde - h_prev)
            dh_tilde = dh * z
            dh_prev = dh * (1 - z)

            # h_tilde = tanh(concat_r @ Wh + bh)
            dh_tilde_raw = dh_tilde * dtanh(h_tilde)
            dWh += concat_r.T @ dh_tilde_raw
            dbh += dh_tilde_raw.sum(axis=0)
            dconcat_r = dh_tilde_raw @ Wh.T
            # concat_r = [x, r * h_prev]
            dx2 = dconcat_r[:, :E]
            d_r_h = dconcat_r[:, E:]
            dr = d_r_h * h_prev
            dh_prev += d_r_h * r

            # r = sigmoid(concat @ Wr + br)
            dr_raw = dr * dsigmoid(r)
            dWr += concat.T @ dr_raw
            dbr += dr_raw.sum(axis=0)
            dconcat_r = dr_raw @ Wr.T

            # z = sigmoid(concat @ Wz + bz)
            dz_raw = dz * dsigmoid(z)
            dWz += concat.T @ dz_raw
            dbz += dz_raw.sum(axis=0)
            dconcat_z = dz_raw @ Wz.T

            dconcat = dconcat_r + dconcat_z
            # concat = [x, h_prev]
            dx1 = dconcat[:, :E]
            dh_prev += dconcat[:, E:]

            dx = dx1 + dx2
            # x = emb[Xb[:, step]]
            np.add.at(demb, Xb[:, step], dx)

            dh_next = dh_prev

        # Gradient clipping
        for g in grads:
            np.clip(g, -CLIP, CLIP, out=g)
        return loss, grads

    # Training loop
    n_tr = X_tr.shape[0]
    steps_per_epoch = math.ceil(n_tr / BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    best_tune_acc = 0.0
    best_params = None

    for step in range(max_steps):
        idx = rng.permutation(n_tr)[:BATCH]
        Xb, yb = X_tr[idx], y_tr[idx]
        loss, grads = loss_and_grad(Xb, yb)
        t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            m[i] = beta1 * m[i] + (1 - beta1) * g
            v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
            m_hat = m[i] / (1 - beta1 ** t)
            v_hat = v[i] / (1 - beta2 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Periodic evaluation on tuning split
        if (step + 1) % steps_per_epoch == 0:
            # Evaluate on tuning split
            correct = 0
            for i in range(0, len(X_tune), BATCH):
                Xb = X_tune[i:i+BATCH]
                yb = y_tune[i:i+BATCH]
                logits, _, _ = forward_batch(Xb)
                pred = logits.argmax(axis=1)
                correct += (pred == yb).sum()
            acc = correct / len(X_tune)
            if acc > best_tune_acc:
                best_tune_acc = acc
                best_params = [p.copy() for p in params]
            # Early stopping could be added here

    # Use best params if found, else last params
    if best_params is not None:
        params = best_params

    # Retrain on full training set (optional, but we can do a few more epochs on full data)
    # For simplicity, we just use the best params from tuning split.
    # However, the contract says: choose settings on tuning split, then train on all of train.
    # We'll do a few epochs on full data starting from best_params.
    if best_params is not None:
        params = best_params
        # Reset Adam state
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        n_full = X_bytes.shape[0]
        steps_full = min(5 * math.ceil(n_full / BATCH), math.ceil(SAMPLES / BATCH))
        for step in range(steps_full):
            idx = rng.permutation(n_full)[:BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    emb, Wz, Wr, Wh, bz, br, bh, V, c = params
    magic = 0x47525531  # 'GRU1'
    header = struct.pack("<5i", magic, E, H, C, d)
    # Order: emb (256*E), Wz, Wr, Wh (each (E+H)*H), bz, br, bh (each H), V (H*C), c (C)
    body = (
        emb.astype("<f4").tobytes() +
        Wz.astype("<f4").tobytes() +
        Wr.astype("<f4").tobytes() +
        Wh.astype("<f4").tobytes() +
        bz.astype("<f4").tobytes() +
        br.astype("<f4").tobytes() +
        bh.astype("<f4").tobytes() +
        V.astype("<f4").tobytes() +
        c.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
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

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (C != 65 || d != 16 || E <= 0 || H <= 0 || C <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected weight size
    size_t expected = 20 +
        (size_t)256 * E * sizeof(float) +
        3 * (size_t)(E + H) * H * sizeof(float) +
        3 * (size_t)H * sizeof(float) +
        (size_t)H * C * sizeof(float) +
        (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += (E + H) * H;
    const float *Wr = p; p += (E + H) * H;
    const float *Wh = p; p += (E + H) * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *V = p; p += H * C;
    const float *c = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *concat = malloc((E + H) * sizeof(float));
    float *concat_r = malloc((E + H) * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *h_new = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Reset hidden state
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            // concat = [e; h]
            memcpy(concat, e, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));
            // z = sigmoid(concat @ Wz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E + H; k++) sum += concat[k] * Wz[k * H + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(concat @ Wr + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E + H; k++) sum += concat[k] * Wr[k * H + j];
                r[j] = sigmoidf(sum);
            }
            // concat_r = [e; r * h]
            memcpy(concat_r, e, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_r[E + j] = r[j] * h[j];
            // h_tilde = tanh(concat_r @ Wh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E + H; k++) sum += concat_r[k] * Wh[k * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h_new = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) h_new[j] = (1 - z[j]) * h[j] + z[j] * h_tilde[j];
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ V + c
        for (int j = 0; j < C; j++) {
            float sum = c[j];
            for (int k = 0; k < H; k++) sum += h[k] * V[k * C + j];
            logits[j] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (logits[j] > logits[best]) best = (unsigned char)j;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```