```hypothesis
Family: label-gru (GRU with shared embeddings). A character-level GRU processes the 16-byte context sequentially, capturing long-range dependencies and generalization beyond n-grams. With hidden size 64 and embedding size 64, it should exceed Kneser-Ney's 0.5157 accuracy while keeping inference cost moderate (~50k Ir/item). Failure would show if accuracy <= 0.51 or cost > 100k Ir/item.
```

```python
"""label-gru: GRU with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: int32 magic 0x4752554E, d, E, H, C; float32 Emb[256][E],
Wz[E][H], Uz[H][H], bz[H], Wr[E][H], Ur[H][H], br[H], Wh[E][H], Uh[H][H], bh[H],
Wout[H][C], bout[C] (all row-major)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
EMBED_DIM = 64
HIDDEN_SIZE = 64
LR = 1e-3
BATCH = 128
EPOCHS = 30
CLIP = 1.0  # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward_batch(emb, params, X, Y):
    """Forward pass for a batch. Returns loss, gradients dict, and cache for backward."""
    B, T = X.shape
    D, H, C = emb.shape[1], params['Wz'].shape[1], params['Wout'].shape[1]
    # Unpack params
    Wz, Uz, bz = params['Wz'], params['Uz'], params['bz']
    Wr, Ur, br = params['Wr'], params['Ur'], params['br']
    Wh, Uh, bh = params['Wh'], params['Uh'], params['bh']
    Wout, bout = params['Wout'], params['bout']

    # Cache
    x_emb = np.zeros((B, T, D), np.float32)
    z = np.zeros((B, T, H), np.float32)
    r = np.zeros((B, T, H), np.float32)
    h_tilde = np.zeros((B, T, H), np.float32)
    h = np.zeros((B, T+1, H), np.float32)  # h[:,0] = 0
    a_z = np.zeros((B, T, H), np.float32)
    a_r = np.zeros((B, T, H), np.float32)
    a_h = np.zeros((B, T, H), np.float32)

    # Forward through time
    for t in range(T):
        x_t = emb[X[:, t]]  # (B, D)
        x_emb[:, t] = x_t
        h_prev = h[:, t]
        a_z[:, t] = x_t @ Wz + h_prev @ Uz + bz
        z[:, t] = sigmoid(a_z[:, t])
        a_r[:, t] = x_t @ Wr + h_prev @ Ur + br
        r[:, t] = sigmoid(a_r[:, t])
        a_h[:, t] = x_t @ Wh + (r[:, t] * h_prev) @ Uh + bh
        h_tilde[:, t] = np.tanh(a_h[:, t])
        h[:, t+1] = (1 - z[:, t]) * h_prev + z[:, t] * h_tilde[:, t]

    # Output
    logits = h[:, T] @ Wout + bout  # (B, C)
    # Softmax + cross-entropy
    logits_max = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - logits_max)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(B), Y] + 1e-12).mean()

    # Backward
    dlogits = probs.copy()
    dlogits[np.arange(B), Y] -= 1.0
    dlogits /= B

    # Gradients dict
    grads = {k: np.zeros_like(v) for k, v in params.items()}
    grads['Emb'] = np.zeros_like(emb)

    # Output layer
    grads['Wout'] = h[:, T].T @ dlogits
    grads['bout'] = dlogits.sum(axis=0)

    dh_next = dlogits @ Wout.T  # (B, H)

    # Backprop through time
    for t in reversed(range(T)):
        # h[:, t+1] = (1 - z) * h_prev + z * h_tilde
        dz = dh_next * (h_tilde[:, t] - h[:, t])
        dh_tilde = dh_next * z[:, t]
        dh_prev = dh_next * (1 - z[:, t])

        # h_tilde = tanh(a_h)
        da_h = dh_tilde * (1 - h_tilde[:, t]**2)
        grads['Wh'] += x_emb[:, t].T @ da_h
        grads['Uh'] += (r[:, t] * h[:, t]).T @ da_h
        grads['bh'] += da_h.sum(axis=0)
        dx_t = da_h @ Wh.T
        d_rh = da_h @ Uh.T  # gradient wrt (r * h_prev)

        # r * h_prev
        dr = d_rh * h[:, t]
        dh_prev += d_rh * r[:, t]

        # z = sigmoid(a_z)
        da_z = dz * z[:, t] * (1 - z[:, t])
        grads['Wz'] += x_emb[:, t].T @ da_z
        grads['Uz'] += h[:, t].T @ da_z
        grads['bz'] += da_z.sum(axis=0)
        dx_t += da_z @ Wz.T
        dh_prev += da_z @ Uz.T

        # r = sigmoid(a_r)
        da_r = dr * r[:, t] * (1 - r[:, t])
        grads['Wr'] += x_emb[:, t].T @ da_r
        grads['Ur'] += h[:, t].T @ da_r
        grads['br'] += da_r.sum(axis=0)
        dx_t += da_r @ Wr.T
        dh_prev += da_r @ Ur.T

        # Embedding gradients
        np.add.at(grads['Emb'], X[:, t], dx_t)

        dh_next = dh_prev

    # Gradient clipping
    for g in grads.values():
        np.clip(g, -CLIP, CLIP, out=g)

    return loss, grads

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16

    rng = np.random.default_rng(SEED)
    n = X.shape[0]

    # Initialize parameters
    params = {}
    params['Emb'] = rng.uniform(-0.1, 0.1, (256, EMBED_DIM)).astype(np.float32)
    # GRU weights: Xavier init
    scale = math.sqrt(6.0 / (EMBED_DIM + HIDDEN_SIZE))
    params['Wz'] = rng.uniform(-scale, scale, (EMBED_DIM, HIDDEN_SIZE)).astype(np.float32)
    params['Uz'] = rng.uniform(-scale, scale, (HIDDEN_SIZE, HIDDEN_SIZE)).astype(np.float32)
    params['bz'] = np.zeros(HIDDEN_SIZE, np.float32)
    params['Wr'] = rng.uniform(-scale, scale, (EMBED_DIM, HIDDEN_SIZE)).astype(np.float32)
    params['Ur'] = rng.uniform(-scale, scale, (HIDDEN_SIZE, HIDDEN_SIZE)).astype(np.float32)
    params['br'] = np.zeros(HIDDEN_SIZE, np.float32)
    params['Wh'] = rng.uniform(-scale, scale, (EMBED_DIM, HIDDEN_SIZE)).astype(np.float32)
    params['Uh'] = rng.uniform(-scale, scale, (HIDDEN_SIZE, HIDDEN_SIZE)).astype(np.float32)
    params['bh'] = np.zeros(HIDDEN_SIZE, np.float32)
    # Output
    scale_out = math.sqrt(6.0 / (HIDDEN_SIZE + C))
    params['Wout'] = rng.uniform(-scale_out, scale_out, (HIDDEN_SIZE, C)).astype(np.float32)
    params['bout'] = np.zeros(C, np.float32)

    # Adam state
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            loss, grads = gru_forward_batch(params['Emb'], params, xb, yb)
            epoch_loss += loss
            batches += 1
            t += 1
            for k in params:
                m, v = state[k]
                g = grads[k]
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # Optional: print progress
        # print(f"Epoch {epoch+1}/{EPOCHS}, loss={epoch_loss/batches:.4f}", file=sys.stderr)

    # Write weights
    magic = 0x4752554E  # 'GRUN'
    out = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN_SIZE, C)
    out += params['Emb'].astype("<f4").tobytes()
    out += params['Wz'].astype("<f4").tobytes()
    out += params['Uz'].astype("<f4").tobytes()
    out += params['bz'].astype("<f4").tobytes()
    out += params['Wr'].astype("<f4").tobytes()
    out += params['Ur'].astype("<f4").tobytes()
    out += params['br'].astype("<f4").tobytes()
    out += params['Wh'].astype("<f4").tobytes()
    out += params['Uh'].astype("<f4").tobytes()
    out += params['bh'].astype("<f4").tobytes()
    out += params['Wout'].astype("<f4").tobytes()
    out += params['bout'].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index). */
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

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4752554E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected weight size
    long expected = 20 +
        256L * E * 4 +
        E * H * 4 * 6 +   // Wz, Uz, Wr, Ur, Wh, Uh
        H * 4 * 3 +       // bz, br, bh
        H * C * 4 +       // Wout
        C * 4;            // bout
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *Emb = p; p += 256 * E;
    const float *Wz = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += E * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += E * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_prev = calloc(H, sizeof(float));
    float *h_cur  = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h_prev, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = Emb + xi[t] * E;
            // z = sigmoid(e*Wz + h_prev*Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E; k++) sum += e[k] * Wz[k * H + j];
                for (int k = 0; k < H; k++) sum += h_prev[k] * Uz[k * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(e*Wr + h_prev*Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E; k++) sum += e[k] * Wr[k * H + j];
                for (int k = 0; k < H; k++) sum += h_prev[k] * Ur[k * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(e*Wh + (r*h_prev)*Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E; k++) sum += e[k] * Wh[k * H + j];
                for (int k = 0; k < H; k++) sum += r[k] * h_prev[k] * Uh[k * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h_cur = (1-z)*h_prev + z*h_tilde
            for (int j = 0; j < H; j++) {
                h_cur[j] = (1.0f - z[j]) * h_prev[j] + z[j] * h_tilde[j];
            }
            // swap
            float *tmp = h_prev; h_prev = h_cur; h_cur = tmp;
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h_prev[j] * Wout[j * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```