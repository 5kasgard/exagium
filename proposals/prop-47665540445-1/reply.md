```hypothesis
Family: label-gru (single-layer GRU with input embeddings). 
Why: GRUs excel at character-level sequence modeling by learning gated recurrent dynamics over the 16-byte context, capturing longer-range dependencies than fixed-order n-grams. 
Failure: Dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost > 500k instructions/item.
```

```python
"""label-gru: single-layer GRU with embeddings for next-byte prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Hyperparameters chosen on last 20% of train.in."""
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning split
GRID = [
    {"E": 32, "H": 64, "lr": 1e-3},
    {"E": 64, "H": 64, "lr": 1e-3},
    {"E": 32, "H": 128, "lr": 1e-3},
    {"E": 64, "H": 128, "lr": 1e-3},
]
BATCH, EPOCHS, L2, SEED = 64, 30, 1e-4, 1
MAGIC = 0x31555247  # "GRU1" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def xavier_uniform(shape, rng):
    limit = math.sqrt(6.0 / sum(shape))
    return rng.uniform(-limit, limit, shape).astype(np.float32)


def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))


class GRU:
    def __init__(self, E, H, C, rng):
        self.E, self.H, self.C = E, H, C
        # Embedding: 256 x E
        self.emb = xavier_uniform((256, E), rng)
        # GRU weights: W (E x H), U (H x H), b (H) for each gate z, r, h
        self.Wz = xavier_uniform((E, H), rng); self.Uz = xavier_uniform((H, H), rng); self.bz = np.zeros(H, np.float32)
        self.Wr = xavier_uniform((E, H), rng); self.Ur = xavier_uniform((H, H), rng); self.br = np.zeros(H, np.float32)
        self.Wh = xavier_uniform((E, H), rng); self.Uh = xavier_uniform((H, H), rng); self.bh = np.zeros(H, np.float32)
        # Output layer
        self.Wo = xavier_uniform((H, C), rng); self.bo = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.emb, self.Wz, self.Uz, self.bz, self.Wr, self.Ur, self.br, self.Wh, self.Uh, self.bh, self.Wo, self.bo]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):  # X: (N, 16) uint8
        N, L = X.shape
        H = self.H
        # Embedding lookup: (N, L, E)
        x_emb = self.emb[X]  # (N, L, E)
        h = np.zeros((N, H), np.float32)
        # Store intermediates for backprop
        hs = np.zeros((N, L+1, H), np.float32)  # hs[:,0] = 0
        zs, rs, h_tildes = np.zeros((N, L, H), np.float32), np.zeros((N, L, H), np.float32), np.zeros((N, L, H), np.float32)
        for t in range(L):
            xt = x_emb[:, t, :]  # (N, E)
            z = sigmoid(xt @ self.Wz + h @ self.Uz + self.bz)
            r = sigmoid(xt @ self.Wr + h @ self.Ur + self.br)
            h_tilde = np.tanh(xt @ self.Wh + (r * h) @ self.Uh + self.bh)
            h = (1 - z) * h + z * h_tilde
            hs[:, t+1] = h
            zs[:, t], rs[:, t], h_tildes[:, t] = z, r, h_tilde
        logits = h @ self.Wo + self.bo  # (N, C)
        return logits, (x_emb, hs, zs, rs, h_tildes)

    def loss_grad(self, logits, y):  # cross-entropy loss and dlogits
        N = logits.shape[0]
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(N), y] + 1e-12).mean()
        dlogits = probs
        dlogits[np.arange(N), y] -= 1.0
        dlogits /= N
        return loss, dlogits.astype(np.float32)

    def backward(self, dlogits, cache, y):
        x_emb, hs, zs, rs, h_tildes = cache
        N, L, E = x_emb.shape
        H = self.H
        # Gradients wrt output layer
        h_last = hs[:, -1, :]  # (N, H)
        dWo = h_last.T @ dlogits  # (H, C)
        dbo = dlogits.sum(axis=0)  # (C,)
        dh_next = dlogits @ self.Wo.T  # (N, H)
        # Initialize parameter gradients
        dWz = np.zeros_like(self.Wz); dUz = np.zeros_like(self.Uz); dbz = np.zeros_like(self.bz)
        dWr = np.zeros_like(self.Wr); dUr = np.zeros_like(self.Ur); dbr = np.zeros_like(self.br)
        dWh = np.zeros_like(self.Wh); dUh = np.zeros_like(self.Uh); dbh = np.zeros_like(self.bh)
        demb = np.zeros_like(self.emb)
        # Backprop through time
        for t in reversed(range(L)):
            h = hs[:, t+1, :]       # (N, H)
            h_prev = hs[:, t, :]    # (N, H)
            xt = x_emb[:, t, :]     # (N, E)
            z = zs[:, t, :]; r = rs[:, t, :]; h_tilde = h_tildes[:, t, :]
            # dh = dh_next + (from next step? actually dh_next already includes contribution from next step's h_prev)
            dh = dh_next
            # h = (1-z)*h_prev + z*h_tilde
            dz = dh * (h_tilde - h_prev)  # (N, H)
            dh_tilde = dh * z
            dh_prev = dh * (1 - z)
            # z = sigmoid(xt@Wz + h_prev@Uz + bz)
            dz_pre = dz * z * (1 - z)
            dWz += xt.T @ dz_pre
            dUz += h_prev.T @ dz_pre
            dbz += dz_pre.sum(axis=0)
            dx_z = dz_pre @ self.Wz.T
            dh_prev += dz_pre @ self.Uz.T
            # r = sigmoid(xt@Wr + h_prev@Ur + br)
            dr_pre = (dh_tilde * (1 - h_tilde**2)) * (h_prev @ self.Uh)  # wait, h_tilde = tanh(xt@Wh + (r*h_prev)@Uh + bh)
            # Actually: h_tilde = tanh(a), a = xt@Wh + (r*h_prev)@Uh + bh
            # dh_tilde/da = 1 - h_tilde^2
            da = dh_tilde * (1 - h_tilde**2)
            dWh += xt.T @ da
            dUh += (r * h_prev).T @ da
            dbh += da.sum(axis=0)
            dx_h = da @ self.Wh.T
            d_rh = da @ self.Uh.T  # (N, H)
            # r*h_prev contribution
            dr = d_rh * h_prev
            dh_prev += d_rh * r
            # r = sigmoid(xt@Wr + h_prev@Ur + br)
            dr_pre = dr * r * (1 - r)
            dWr += xt.T @ dr_pre
            dUr += h_prev.T @ dr_pre
            dbr += dr_pre.sum(axis=0)
            dx_r = dr_pre @ self.Wr.T
            dh_prev += dr_pre @ self.Ur.T
            # Accumulate dx for embedding
            dx = dx_z + dx_r + dx_h
            # Scatter into demb
            np.add.at(demb, X[:, t], dx)
            dh_next = dh_prev
        # Add L2 regularization gradients
        for p, dp in zip(self.params, [demb, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWo, dbo]):
            dp += L2 * p
        return [demb, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWo, dbo]

    def adam_step(self, grads, lr):
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * g * g
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, X):  # X: (N, 16) uint8
        logits, _ = self.forward(X)
        return logits.argmax(axis=1)

    def save(self, path):
        # Pack: magic, d=16, E, H, C, then arrays in order
        d = 16
        header = struct.pack("<5i", MAGIC, d, self.E, self.H, self.C)
        arrays = [self.emb, self.Wz, self.Uz, self.bz, self.Wr, self.Ur, self.br, self.Wh, self.Uh, self.bh, self.Wo, self.bo]
        body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
        open(path, "wb").write(header + body)


def evaluate(model, X, y):
    pred = model.predict(X)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    # Tuning split: last 20%
    split = int(0.8 * N)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc, best_model, best_cfg = -1, None, None
    for cfg in GRID:
        model = GRU(cfg["E"], cfg["H"], C, rng)
        # Train on tuning train split
        for epoch in range(EPOCHS):
            order = rng.permutation(len(X_tr))
            for s in range(0, len(X_tr), BATCH):
                idx = order[s:s+BATCH]
                xb, yb = X_tr[idx], y_tr[idx]
                logits, cache = model.forward(xb)
                loss, dlogits = model.loss_grad(logits, yb)
                grads = model.backward(dlogits, cache, yb)
                model.adam_step(grads, cfg["lr"])
        acc = evaluate(model, X_val, y_val)
        if acc > best_acc:
            best_acc, best_model, best_cfg = acc, model, cfg
    # Retrain best on full data
    rng = np.random.default_rng(SEED)
    model = GRU(best_cfg["E"], best_cfg["H"], C, rng)
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = model.forward(xb)
            loss, dlogits = model.loss_grad(logits, yb)
            grads = model.backward(dlogits, cache, yb)
            model.adam_step(grads, best_cfg["lr"])
    model.save(sys.argv[4])


if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x31555247) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    // Expected size: header(20) + emb(256*E) + Wz(E*H) + Uz(H*H) + bz(H) + Wr(E*H) + Ur(H*H) + br(H) + Wh(E*H) + Uh(H*H) + bh(H) + Wo(H*C) + bo(C)
    long expected = 20
        + 4L * (256L * E
        + 3L * (E * H + H * H + H)
        + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += E * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += E * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += E * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wo = p; p += H * C;
    const float *bo = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *xt = emb + xi[t] * E;
            // z = sigmoid(xt*Wz + h*Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int e = 0; e < E; e++) sum += xt[e] * Wz[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * Uz[hh * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(xt*Wr + h*Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int e = 0; e < E; e++) sum += xt[e] * Wr[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += h[hh] * Ur[hh * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(xt*Wh + (r*h)*Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int e = 0; e < E; e++) sum += xt[e] * Wh[e * H + j];
                for (int hh = 0; hh < H; hh++) sum += r[hh] * h[hh] * Uh[hh * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h_new = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h*Wo + bo
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wo[j * C + c];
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