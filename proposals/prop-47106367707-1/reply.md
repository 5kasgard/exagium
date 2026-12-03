```hypothesis
We propose a tiny GRU (label-minigru) that processes the 16‑byte context sequentially with a 64‑dim embedding and a 64‑unit GRU, followed by a linear projection to 65 classes. Unlike the existing bag‑of‑words MLP (label‑mlp16) or fixed‑order n‑gram (label‑kn), the GRU can model variable‑length dependencies within the 16‑byte window and share statistical strength across positions via recurrent weight tying. We expect this to exceed label‑kn’s 0.5157 dev accuracy. If dev accuracy ≤ 0.5157, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# hyper‑parameters (chosen on tuning split, then frozen)
EMBED_DIM = 64
HIDDEN_SIZE = 64
BATCH_SIZE = 64
LR = 1e-3
L2 = 1e-5
EPOCHS = 20
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    # vocabulary from card
    vocab = [c.encode('ascii')[0] for c in card["class_chars"]]
    V = len(vocab)          # 65
    byte_to_idx = {b: i for i, b in enumerate(vocab)}
    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    # map to indices 0..64
    X = np.vectorize(byte_to_idx.get)(X_bytes)
    y = np.vectorize(byte_to_idx.get)(y_bytes)
    n = X.shape[0]

    # split last 20% for validation (file order)
    val_start = int(n * 0.8)
    X_train, X_val = X[:val_start], X[val_start:]
    y_train, y_val = y[:val_start], y[val_start:]

    rng = np.random.default_rng(SEED)
    # init parameters
    embed = (rng.uniform(-0.1, 0.1, (V, EMBED_DIM))).astype(np.float32)
    # GRU gates: update (z), reset (r), candidate (h)
    Wz = (rng.uniform(-0.1, 0.1, (EMBED_DIM, HIDDEN_SIZE))).astype(np.float32)
    Uz = (rng.uniform(-0.1, 0.1, (HIDDEN_SIZE, HIDDEN_SIZE))).astype(np.float32)
    bz = np.zeros(HIDDEN_SIZE, np.float32)
    Wr = (rng.uniform(-0.1, 0.1, (EMBED_DIM, HIDDEN_SIZE))).astype(np.float32)
    Ur = (rng.uniform(-0.1, 0.1, (HIDDEN_SIZE, HIDDEN_SIZE))).astype(np.float32)
    br = np.zeros(HIDDEN_SIZE, np.float32)
    Wh = (rng.uniform(-0.1, 0.1, (EMBED_DIM, HIDDEN_SIZE))).astype(np.float32)
    Uh = (rng.uniform(-0.1, 0.1, (HIDDEN_SIZE, HIDDEN_SIZE))).astype(np.float32)
    bh = np.zeros(HIDDEN_SIZE, np.float32)
    # output
    Wy = (rng.uniform(-0.1, 0.1, (HIDDEN_SIZE, V))).astype(np.float32)
    by = np.zeros(V, np.float32)

    params = [embed, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wy, by]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
    def softmax(x): 
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x); return e / e.sum(axis=1, keepdims=True)

    def forward_batch(x_idx, h0=None):
        """x_idx: (B, 16) -> returns (logits, cache)"""
        B = x_idx.shape[0]
        h = np.zeros((B, HIDDEN_SIZE), np.float32) if h0 is None else h0
        cache = []
        for step in range(16):
            x = embed[x_idx[:, step]]          # (B, E)
            z = sigmoid(x @ Wz + h @ Uz + bz)
            r = sigmoid(x @ Wr + h @ Ur + br)
            h_tilde = np.tanh(x @ Wh + (r * h) @ Uh + bh)
            h_new = (1 - z) * h + z * h_tilde
            cache.append((x, h, z, r, h_tilde, h_new))
            h = h_new
        logits = h @ Wy + by
        return logits, cache

    def loss_and_grad(x_idx, y_idx):
        B = x_idx.shape[0]
        logits, cache = forward_batch(x_idx)
        probs = softmax(logits)
        loss = -np.log(probs[np.arange(B), y_idx] + 1e-12).mean()
        # gradient of cross‑entropy
        dlogits = probs.copy()
        dlogits[np.arange(B), y_idx] -= 1.0
        dlogits /= B
        # output layer
        h_final = cache[-1][5]
        dWy = h_final.T @ dlogits
        dby = dlogits.sum(axis=0)
        dh = dlogits @ Wy.T
        # backprop through time
        dWz = dUz = dbz = np.zeros_like(Wz), np.zeros_like(Uz), np.zeros_like(bz)
        dWr = dUr = dbr = np.zeros_like(Wr), np.zeros_like(Ur), np.zeros_like(br)
        dWh = dUh = dbh = np.zeros_like(Wh), np.zeros_like(Uh), np.zeros_like(bh)
        dembed = np.zeros_like(embed)
        for step in reversed(range(16)):
            x, h_prev, z, r, h_tilde, h_new = cache[step]
            # dh is gradient wrt h_new at this step
            dz = dh * (h_tilde - h_prev) * z * (1 - z)
            dr = dh * z * (1 - h_tilde**2) * (h_prev @ Uh) * r * (1 - r)
            dh_tilde = dh * z * (1 - h_tilde**2)
            # gradients for gates
            dWz[0] += x.T @ dz
            dUz[0] += h_prev.T @ dz
            dbz[0] += dz.sum(axis=0)
            dWr[0] += x.T @ dr
            dUr[0] += h_prev.T @ dr
            dbr[0] += dr.sum(axis=0)
            dWh[0] += x.T @ dh_tilde
            dUh[0] += (r * h_prev).T @ dh_tilde
            dbh[0] += dh_tilde.sum(axis=0)
            # propagate to embedding and previous h
            dembed[x_idx[:, step]] += dz @ Wz.T + dr @ Wr.T + dh_tilde @ Wh.T
            dh = (dz @ Uz.T) + (dr @ Ur.T) + (dh_tilde @ Uh.T * r) + (dh * (1 - z))
        # L2 regularization gradients
        for p, dp in zip(params, [dembed, dWz[0], dUz[0], dbz[0], dWr[0], dUr[0], dbr[0],
                                  dWh[0], dUh[0], dbh[0], dWy, dby]):
            if p.ndim > 1:
                dp += L2 * p
        grads = [dembed, dWz[0], dUz[0], dbz[0], dWr[0], dUr[0], dbr[0],
                 dWh[0], dUh[0], dbh[0], dWy, dby]
        return loss, grads

    # training loop
    best_val_acc = 0.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH_SIZE):
            idx = order[s:s+BATCH_SIZE]
            xb, yb = X_train[idx], y_train[idx]
            loss, grads = loss_and_grad(xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation accuracy
        val_logits, _ = forward_batch(X_val)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # final training on all data with best hyperparameters (here we just keep the best params)
    embed, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wy, by = best_params

    # write weights.bin
    # header: magic, d=16, vocab_size=65, embed_dim, hidden_size, num_classes=65
    header = struct.pack("<6i", 0x47525531, 16, V, EMBED_DIM, HIDDEN_SIZE, V)
    # order: embed, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wy, by
    body = (embed.astype("<f4").tobytes() +
            Wz.astype("<f4").tobytes() + Uz.astype("<f4").tobytes() + bz.astype("<f4").tobytes() +
            Wr.astype("<f4").tobytes() + Ur.astype("<f4").tobytes() + br.astype("<f4").tobytes() +
            Wh.astype("<f4").tobytes() + Uh.astype("<f4").tobytes() + bh.astype("<f4").tobytes() +
            Wy.astype("<f4").tobytes() + by.astype("<f4").tobytes())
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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], V = hd[2], E = hd[3], H = hd[4], C = hd[5];
    if (d != 16 || V != 65 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 24
        + (size_t)V * E * 4
        + (size_t)E * H * 4 + (size_t)H * H * 4 + (size_t)H * 4   // Wz, Uz, bz
        + (size_t)E * H * 4 + (size_t)H * H * 4 + (size_t)H * 4   // Wr, Ur, br
        + (size_t)E * H * 4 + (size_t)H * H * 4 + (size_t)H * 4   // Wh, Uh, bh
        + (size_t)H * C * 4 + (size_t)C * 4;                      // Wy, by
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *embed = p; p += (size_t)V * E;
    const float *Wz = p; p += (size_t)E * H;
    const float *Uz = p; p += (size_t)H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += (size_t)E * H;
    const float *Ur = p; p += (size_t)H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += (size_t)E * H;
    const float *Uh = p; p += (size_t)H * H;
    const float *bh = p; p += H;
    const float *Wy = p; p += (size_t)H * C;
    const float *by = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *h_new = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            const float *e = embed + xi[step] * E;
            // x_emb = e
            for (int j = 0; j < H; j++) {
                float sum_z = bz[j], sum_r = br[j], sum_h = bh[j];
                for (int k2 = 0; k2 < E; k2++) {
                    sum_z += e[k2] * Wz[k2 * H + j];
                    sum_r += e[k2] * Wr[k2 * H + j];
                    sum_h += e[k2] * Wh[k2 * H + j];
                }
                for (int k2 = 0; k2 < H; k2++) {
                    sum_z += h[k2] * Uz[k2 * H + j];
                    sum_r += h[k2] * Ur[k2 * H + j];
                    sum_h += (r[k2] * h[k2]) * Uh[k2 * H + j];
                }
                z[j] = sigmoid(sum_z);
                r[j] = sigmoid(sum_r);
                h_tilde[j] = tanh_f(sum_h);
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wy[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```