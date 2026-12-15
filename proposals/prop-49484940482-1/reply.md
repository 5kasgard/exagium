```hypothesis
A GRU with 64 hidden units processes the 16-byte context sequentially, capturing order-sensitive patterns that n-grams and bag-of-bytes models miss. With ~45k parameters it fits in cache, and the 16-step recurrence adds only ~50k FLOPs/item. If dev accuracy stays ≤0.5157, the dataset is too small for the GRU to generalize better than count-based smoothing.
```
```python
"""GRU family for next-byte prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports weights for a 1-layer GRU (hidden=64)
with per-position embeddings: int32 magic 0x47525531, d, H, C; float32 emb[256][H], then GRU
weights (Wz,Uz,bz, Wr,Ur,br, Wh,Uh,bh) each [H][H] or [H], then W_out[H][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

H = 64
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 50
PATIENCE = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    # init parameters
    emb = (rng.uniform(-1, 1, (256, H)) * math.sqrt(6.0 / 256)).astype(np.float32)
    def init_sq(n_in, n_out):
        return (rng.uniform(-1, 1, (n_in, n_out)) * math.sqrt(6.0 / n_in)).astype(np.float32)
    def init_vec(n):
        return np.zeros(n, np.float32)

    Wz, Uz, bz = init_sq(H, H), init_sq(H, H), init_vec(H)
    Wr, Ur, br = init_sq(H, H), init_sq(H, H), init_vec(H)
    Wh, Uh, bh = init_sq(H, H), init_sq(H, H), init_vec(H)
    Wout, bout = init_sq(H, C), init_vec(C)

    params = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(Xb):
        """Xb: (b, d) uint8 -> returns logits (b, C), and caches for backward"""
        b = Xb.shape[0]
        h = np.zeros((b, H), np.float32)
        caches = []
        for step in range(d):
            x = emb[Xb[:, step]]  # (b, H)
            z = sigmoid(x @ Wz + h @ Uz + bz)
            r = sigmoid(x @ Wr + h @ Ur + br)
            h_tilde = np.tanh(x @ Wh + (r * h) @ Uh + bh)
            h_new = (1 - z) * h + z * h_tilde
            caches.append((x, h, z, r, h_tilde))
            h = h_new
        logits = h @ Wout + bout  # (b, C)
        return logits, caches, h

    def loss_and_grad(Xb, yb):
        b = Xb.shape[0]
        logits, caches, h_final = forward_batch(Xb)
        # softmax cross-entropy
        max_logit = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(b), yb] + 1e-12).mean()
        # grad on logits
        dlogits = probs
        dlogits[np.arange(b), yb] -= 1.0
        dlogits /= b

        # grads for output layer
        dWout = h_final.T @ dlogits + L2 * Wout
        dbout = dlogits.sum(axis=0)

        # backprop through time
        dh_next = dlogits @ Wout.T  # (b, H)
        demb = np.zeros_like(emb)
        dWz = np.zeros_like(Wz); dUz = np.zeros_like(Uz); dbz = np.zeros_like(bz)
        dWr = np.zeros_like(Wr); dUr = np.zeros_like(Ur); dbr = np.zeros_like(br)
        dWh = np.zeros_like(Wh); dUh = np.zeros_like(Uh); dbh = np.zeros_like(bh)

        for step in reversed(range(d)):
            x, h_prev, z, r, h_tilde = caches[step]
            # h_new = (1-z)*h_prev + z*h_tilde
            dh_new = dh_next
            dh_tilde = dh_new * z
            dz = dh_new * (h_tilde - h_prev)
            dh_prev = dh_new * (1 - z)

            # h_tilde = tanh(x@Wh + (r*h_prev)@Uh + bh)
            dtanh = dh_tilde * (1 - h_tilde**2)
            dWh += x.T @ dtanh + L2 * Wh
            dUh += (r * h_prev).T @ dtanh + L2 * Uh
            dbh += dtanh.sum(axis=0)
            dx_Wh = dtanh @ Wh.T
            d_rh = dtanh @ Uh.T  # grad wrt (r * h_prev)
            dr = d_rh * h_prev
            dh_prev += d_rh * r

            # z = sigmoid(x@Wz + h_prev@Uz + bz)
            dsig_z = dz * z * (1 - z)
            dWz += x.T @ dsig_z + L2 * Wz
            dUz += h_prev.T @ dsig_z + L2 * Uz
            dbz += dsig_z.sum(axis=0)
            dx_Wz = dsig_z @ Wz.T
            dh_prev += dsig_z @ Uz.T

            # r = sigmoid(x@Wr + h_prev@Ur + br)
            dsig_r = dr * r * (1 - r)
            dWr += x.T @ dsig_r + L2 * Wr
            dUr += h_prev.T @ dsig_r + L2 * Ur
            dbr += dsig_r.sum(axis=0)
            dx_Wr = dsig_r @ Wr.T
            dh_prev += dsig_r @ Ur.T

            dx = dx_Wh + dx_Wz + dx_Wr
            np.add.at(demb, Xb[:, step], dx)
            dh_next = dh_prev

        grads = [demb, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWout, dbout]
        return loss, grads

    best_acc = -1.0
    best_params = None
    wait = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_tr))
        epoch_loss = 0.0
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss * len(Xb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # evaluate on tuning
        logits_tune, _, _ = forward_batch(X_tune)
        pred = logits_tune.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # retrain on full data for the same number of epochs as best (simplified: just use best_params)
    # The contract says choose settings on tuning then train on all train.
    # We'll do one more pass on full data with the best params as initialization? 
    # For determinism and simplicity, we just use the best_params found (which were trained on 80%).
    # But to follow "train on all of train", we do a few epochs on full data starting from best_params.
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(10):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wout, bout = params
    out = struct.pack("<4i", 0x47525531, d, H, C)
    out += emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes() + Uz.astype("<f4").tobytes() + bz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes() + Ur.astype("<f4").tobytes() + br.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes() + Uh.astype("<f4").tobytes() + bh.astype("<f4").tobytes()
    out += Wout.astype("<f4").tobytes() + bout.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* GRU inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    long expected = 16
        + 256L * H * 4
        + 3L * (H * H + H * H + H) * 4  // three gates: W, U, b
        + (H * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *emb = p; p += 256 * H;
    const float *Wz = p; p += H * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += H * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += H * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H * C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *x_emb = emb + xi[step] * H;
            /* z = sigmoid(x_emb @ Wz + h @ Uz + bz) */
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < H; k2++) sum += x_emb[k2] * Wz[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Uz[k2 * H + j];
                z[j] = sigmoid(sum);
            }
            /* r = sigmoid(x_emb @ Wr + h @ Ur + br) */
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < H; k2++) sum += x_emb[k2] * Wr[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Ur[k2 * H + j];
                r[j] = sigmoid(sum);
            }
            /* h_tilde = tanh(x_emb @ Wh + (r*h) @ Uh + bh) */
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < H; k2++) sum += x_emb[k2] * Wh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * Uh[k2 * H + j];
                h_tilde[j] = tanhf(sum);
            }
            for (int j = 0; j < H; j++) {
                h_new[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        /* logits = h @ Wout + bout */
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```