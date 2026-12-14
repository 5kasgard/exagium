```hypothesis
Family: label-gru. A small GRU with shared byte embeddings (E=32, H=64) processes the 16-byte sequence. GRUs capture long-range dependencies better than n-grams on small data, and embeddings reduce sparsity. If dev accuracy ≤ 0.5157 or inference cost exceeds label-kn, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split)
E = 32          # embedding dimension
H = 64          # GRU hidden size
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
L2 = 1e-5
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

def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)

def cross_entropy_loss(logits, y):
    # logits: (batch, C), y: (batch,)
    p = softmax(logits)
    return -np.log(p[np.arange(len(y)), y] + 1e-12).mean()

def gru_forward(x_emb, params, h0=None):
    """
    x_emb: (batch, T, E)
    params: dict with keys Wz, Wr, Wh, bz, br, bh, Wout, bout
    Returns: h_last (batch, H), cache for backward
    """
    batch, T, E = x_emb.shape
    H = params['Wz'].shape[1]
    if h0 is None:
        h = np.zeros((batch, H), dtype=np.float32)
    else:
        h = h0.astype(np.float32)
    cache = []
    for t in range(T):
        x = x_emb[:, t, :]  # (batch, E)
        concat = np.concatenate([x, h], axis=1)  # (batch, E+H)
        z = sigmoid(concat @ params['Wz'] + params['bz'])
        r = sigmoid(concat @ params['Wr'] + params['br'])
        concat_r = np.concatenate([x, r * h], axis=1)
        h_tilde = np.tanh(concat_r @ params['Wh'] + params['bh'])
        h = (1 - z) * h + z * h_tilde
        cache.append((x, h, z, r, h_tilde, concat, concat_r))
    return h, cache

def gru_backward(dh_last, cache, params, batch):
    """
    dh_last: gradient wrt final hidden state (batch, H)
    Returns gradients for all parameters and input embeddings (summed over time)
    """
    H = dh_last.shape[1]
    E = cache[0][0].shape[1]
    dWz = np.zeros_like(params['Wz'])
    dWr = np.zeros_like(params['Wr'])
    dWh = np.zeros_like(params['Wh'])
    dbz = np.zeros_like(params['bz'])
    dbr = np.zeros_like(params['br'])
    dbh = np.zeros_like(params['bh'])
    dx_emb = np.zeros((batch, len(cache), E), dtype=np.float32)
    dh_next = dh_last.copy()
    for t in reversed(range(len(cache))):
        x, h, z, r, h_tilde, concat, concat_r = cache[t]
        # h = (1-z)*h_prev + z*h_tilde
        # dh_prev = dh * (1-z) + ... from next step? Actually h_prev is h from previous step.
        # We have dh_next which is gradient wrt h at this step (after update).
        # So dh = dh_next
        dh = dh_next
        # gradient wrt z
        dz = dh * (h_tilde - h) * z * (1 - z)  # (batch, H)
        # gradient wrt h_tilde
        dh_tilde = dh * z * (1 - h_tilde**2)   # (batch, H)
        # gradient wrt r
        dr = (dh_tilde @ params['Wh'][E:, :].T) * h * r * (1 - r)  # (batch, H)
        # gradient wrt concat for z
        dconcat_z = np.zeros_like(concat)
        dconcat_z[:, :E] = dz @ params['Wz'][:E, :].T
        dconcat_z[:, E:] = dz @ params['Wz'][E:, :].T
        dbz += dz.sum(axis=0)
        dWz += concat.T @ dz
        # gradient wrt concat for r
        dconcat_r = np.zeros_like(concat)
        dconcat_r[:, :E] = dr @ params['Wr'][:E, :].T
        dconcat_r[:, E:] = dr @ params['Wr'][E:, :].T
        dbr += dr.sum(axis=0)
        dWr += concat.T @ dr
        # gradient wrt concat_r for h_tilde
        dconcat_rt = np.zeros_like(concat_r)
        dconcat_rt[:, :E] = dh_tilde @ params['Wh'][:E, :].T
        dconcat_rt[:, E:] = dh_tilde @ params['Wh'][E:, :].T
        dbh += dh_tilde.sum(axis=0)
        dWh += concat_r.T @ dh_tilde
        # propagate to x and h_prev
        dx_emb[:, t, :] = dconcat_z[:, :E] + dconcat_r[:, :E] + dconcat_rt[:, :E]
        # gradient to h_prev from three paths:
        # 1. through (1-z) term: dh * (1-z)
        # 2. through z gate: dconcat_z[:, E:]
        # 3. through r gate: dconcat_r[:, E:] * r
        # 4. through h_tilde: dconcat_rt[:, E:] * r
        dh_prev = dh * (1 - z) + dconcat_z[:, E:] + dconcat_r[:, E:] * r + dconcat_rt[:, E:] * r
        dh_next = dh_prev
    return dx_emb, dWz, dWr, dWh, dbz, dbr, dbh

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    V = 256

    # Split: last 20% for tuning (validation), but we train on all after choosing hyperparams.
    # We'll just train on all data with fixed hyperparams.
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    scale = np.sqrt(6.0 / (E + H))
    params = {}
    params['emb'] = (rng.uniform(-1, 1, (V, E)) * scale).astype(np.float32)
    params['Wz'] = (rng.uniform(-1, 1, (E + H, H)) * scale).astype(np.float32)
    params['Wr'] = (rng.uniform(-1, 1, (E + H, H)) * scale).astype(np.float32)
    params['Wh'] = (rng.uniform(-1, 1, (E + H, H)) * scale).astype(np.float32)
    params['bz'] = np.zeros(H, np.float32)
    params['br'] = np.zeros(H, np.float32)
    params['bh'] = np.zeros(H, np.float32)
    params['Wout'] = (rng.uniform(-1, 1, (H, C)) * np.sqrt(6.0 / H)).astype(np.float32)
    params['bout'] = np.zeros(C, np.float32)

    # Adam state
    adam_m = {k: np.zeros_like(v) for k, v in params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in params.items()}
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]  # (batch, d)
            y_batch = y[idx]
            batch_size = len(idx)
            # Embedding lookup
            x_emb = params['emb'][x_batch]  # (batch, d, E)
            # Forward GRU
            h_last, cache = gru_forward(x_emb, params)
            # Output layer
            logits = h_last @ params['Wout'] + params['bout']  # (batch, C)
            loss = cross_entropy_loss(logits, y_batch)
            epoch_loss += loss * batch_size
            batches += batch_size
            # Backward
            # dlogits
            probs = softmax(logits)
            probs[np.arange(batch_size), y_batch] -= 1.0
            dlogits = probs / batch_size  # (batch, C)
            # dWout, dbout
            dWout = h_last.T @ dlogits
            dbout = dlogits.sum(axis=0)
            # dh_last
            dh_last = dlogits @ params['Wout'].T
            # GRU backward
            dx_emb, dWz, dWr, dWh, dbz, dbr, dbh = gru_backward(dh_last, cache, params, batch_size)
            # Embedding gradients
            demb = np.zeros_like(params['emb'])
            np.add.at(demb, x_batch.reshape(-1), dx_emb.reshape(-1, E))
            # Collect gradients
            grads = {
                'emb': demb,
                'Wz': dWz, 'Wr': dWr, 'Wh': dWh,
                'bz': dbz, 'br': dbr, 'bh': dbh,
                'Wout': dWout, 'bout': dbout
            }
            # L2 regularization
            for k in params:
                grads[k] += L2 * params[k]
            # Gradient clipping
            total_norm = np.sqrt(sum(np.sum(g**2) for g in grads.values()))
            if total_norm > CLIP:
                factor = CLIP / total_norm
                for k in grads:
                    grads[k] *= factor
            # Adam update
            t += 1
            for k in params:
                m, v = adam_m[k], adam_v[k]
                g = grads[k]
                m[:] = beta1 * m + (1 - beta1) * g
                v[:] = beta2 * v + (1 - beta2) * g * g
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # Optional: print epoch loss
        # print(f"epoch {epoch} loss {epoch_loss/batches:.4f}", file=sys.stderr)

    # Write weights.bin
    # Format: magic, d, E, H, C, V
    # Then emb (V*E), Wz ((E+H)*H), Wr, Wh, bz, br, bh, Wout (H*C), bout
    magic = 0x47525531  # "GRU1"
    out = struct.pack("<5i", magic, d, E, H, C)
    out += params['emb'].astype("<f4").tobytes()
    out += params['Wz'].astype("<f4").tobytes()
    out += params['Wr'].astype("<f4").tobytes()
    out += params['Wh'].astype("<f4").tobytes()
    out += params['bz'].astype("<f4").tobytes()
    out += params['br'].astype("<f4").tobytes()
    out += params['bh'].astype("<f4").tobytes()
    out += params['Wout'].astype("<f4").tobytes()
    out += params['bout'].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    int V = 256;
    // Expected size: 20 + V*E*4 + 3*(E+H)*H*4 + 3*H*4 + H*C*4 + C*4
    long expected = 20L + (long)V*E*4 + 3L*(E+H)*H*4 + 3L*H*4 + (long)H*C*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(wb + 20);
    const float *Wz = emb + (long)V * E;
    const float *Wr = Wz + (long)(E+H) * H;
    const float *Wh = Wr + (long)(E+H) * H;
    const float *bz = Wh + (long)(E+H) * H;
    const float *br = bz + H;
    const float *bh = br + H;
    const float *Wout = bh + H;
    const float *bout = Wout + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Allocate buffers
    float *x_emb = malloc(sizeof(float) * d * E);
    float *h = calloc(H, sizeof(float));
    float *z = malloc(sizeof(float) * H);
    float *r = malloc(sizeof(float) * H);
    float *h_tilde = malloc(sizeof(float) * H);
    float *concat = malloc(sizeof(float) * (E+H));
    float *concat_r = malloc(sizeof(float) * (E+H));
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Reset hidden state
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            // Embedding lookup
            const float *e = emb + (long)xi[t] * E;
            // concat = [e; h]
            memcpy(concat, e, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));
            // z = sigmoid(concat @ Wz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += concat[k2] * Wz[(long)k2 * H + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(concat @ Wr + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += concat[k2] * Wr[(long)k2 * H + j];
                r[j] = sigmoidf(sum);
            }
            // concat_r = [e; r * h]
            memcpy(concat_r, e, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_r[E + j] = r[j] * h[j];
            // h_tilde = tanh(concat_r @ Wh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E+H; k2++) sum += concat_r[k2] * Wh[(long)k2 * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[(long)j * C + c];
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