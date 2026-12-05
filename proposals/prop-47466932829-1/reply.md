```hypothesis
Family: label-gru (character-level GRU with shared embeddings). A small GRU (E=48, H=96) processes the 16-byte context sequentially, sharing parameters across positions unlike fixed-position MLPs. This captures variable-order sequential dependencies similar to n-grams but with learned interpolation and long-range carry, which should exceed Kneser-Ney's 0.5157 on this 16-byte context task. If dev accuracy ≤ 0.5157, the hypothesis fails: the fixed 16-byte window does not benefit from recurrent modeling beyond what high-order KN already captures.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 48          # embedding dim
H = 96          # GRU hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30     # tuned on validation split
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

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Load all data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    # Split: first 80% train, last 20% tune (file order)
    split = int(0.8 * n_all)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_va, y_va = X_all[split:], y_all[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    def init_w(fan_in, fan_out):
        return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)
    def init_b(size):
        return np.zeros(size, np.float32)

    W_z, U_z, b_z = init_w(E, H), init_w(H, H), init_b(H)
    W_r, U_r, b_r = init_w(E, H), init_w(H, H), init_b(H)
    W_h, U_h, b_h = init_w(E, H), init_w(H, H), init_b(H)
    W_out, b_out = init_w(H, C), init_b(C)

    params = [emb, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(Xb):  # Xb: (B, d) uint8
        B = Xb.shape[0]
        h = np.zeros((B, H), np.float32)
        # Store for backward
        hs = np.zeros((d, B, H), np.float32)      # h after each step
        zs = np.zeros((d, B, H), np.float32)
        rs = np.zeros((d, B, H), np.float32)
        hts = np.zeros((d, B, H), np.float32)
        xs = np.zeros((d, B, E), np.float32)
        for step in range(d):
            x = emb[Xb[:, step]]                  # (B, E)
            xs[step] = x
            h_prev = h
            z = sigmoid(x @ W_z + h_prev @ U_z + b_z)
            r = sigmoid(x @ W_r + h_prev @ U_r + b_r)
            h_tilde = np.tanh(x @ W_h + (r * h_prev) @ U_h + b_h)
            h = (1 - z) * h_prev + z * h_tilde
            hs[step] = h
            zs[step] = z
            rs[step] = r
            hts[step] = h_tilde
        logits = h @ W_out + b_out                # (B, C)
        return logits, (hs, zs, rs, hts, xs, Xb)

    def loss_acc(logits, yb):
        probs = softmax(logits)
        loss = -np.log(probs[np.arange(len(yb)), yb] + 1e-12).mean()
        acc = (probs.argmax(1) == yb).mean()
        return loss, acc, probs

    def backward_batch(yb, probs, cache):
        hs, zs, rs, hts, xs, Xb = cache
        B = yb.shape[0]
        # Output gradient
        dlogits = probs.copy()
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B

        # Grad accumulators
        g_emb = np.zeros_like(emb)
        g_Wz, g_Uz, g_bz = np.zeros_like(W_z), np.zeros_like(U_z), np.zeros_like(b_z)
        g_Wr, g_Ur, g_br = np.zeros_like(W_r), np.zeros_like(U_r), np.zeros_like(b_r)
        g_Wh, g_Uh, g_bh = np.zeros_like(W_h), np.zeros_like(U_h), np.zeros_like(b_h)
        g_Wout, g_bout = np.zeros_like(W_out), np.zeros_like(b_out)

        # Output layer
        h_last = hs[-1]
        g_Wout = h_last.T @ dlogits
        g_bout = dlogits.sum(0)
        dh = dlogits @ W_out.T                    # (B, H)

        # BPTT
        for step in reversed(range(d)):
            h = hs[step]
            z = zs[step]
            r = rs[step]
            h_tilde = hts[step]
            x = xs[step]
            Xb_step = Xb[:, step]
            if step == 0:
                h_prev = np.zeros((B, H), np.float32)
            else:
                h_prev = hs[step-1]

            # h = (1-z)*h_prev + z*h_tilde
            dz = dh * (h_tilde - h_prev)
            dh_tilde = dh * z
            dh_prev = dh * (1 - z)

            # h_tilde = tanh(x @ W_h + (r * h_prev) @ U_h + b_h)
            dtanh = dh_tilde * (1 - h_tilde * h_tilde)
            g_Wh += x.T @ dtanh
            g_bh += dtanh.sum(0)
            g_Uh += (r * h_prev).T @ dtanh
            d_rh = dtanh @ U_h.T                  # (B, H)
            dr = d_rh * h_prev
            dh_prev += d_rh * r

            # z = sigmoid(x @ W_z + h_prev @ U_z + b_z)
            dsig_z = dz * z * (1 - z)
            g_Wz += x.T @ dsig_z
            g_bz += dsig_z.sum(0)
            g_Uz += h_prev.T @ dsig_z
            dh_prev += dsig_z @ U_z.T

            # r = sigmoid(x @ W_r + h_prev @ U_r + b_r)
            dsig_r = dr * r * (1 - r)
            g_Wr += x.T @ dsig_r
            g_br += dsig_r.sum(0)
            g_Ur += h_prev.T @ dsig_r
            dh_prev += dsig_r @ U_r.T

            # x gradient -> embedding
            dx = dsig_z @ W_z.T + dsig_r @ W_r.T + dtanh @ W_h.T
            # accumulate embedding gradients
            for i in range(B):
                g_emb[Xb_step[i]] += dx[i]

            dh = dh_prev

        # L2 regularization gradients
        for p, gp in [(W_z, g_Wz), (U_z, g_Uz), (W_r, g_Wr), (U_r, g_Ur),
                      (W_h, g_Wh), (U_h, g_Uh), (W_out, g_Wout)]:
            gp += L2 * p

        grads = [g_emb, g_Wz, g_Uz, g_bz, g_Wr, g_Ur, g_br, g_Wh, g_Uh, g_bh, g_Wout, g_bout]
        return grads

    def update(params, grads):
        nonlocal t
        t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            # clip
            g = np.clip(g, -CLIP, CLIP)
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * g * g
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    def evaluate(X, y):
        total_loss, total_acc, n = 0.0, 0.0, 0
        for s in range(0, len(X), BATCH):
            Xb, yb = X[s:s+BATCH], y[s:s+BATCH]
            logits, _ = forward_batch(Xb)
            loss, acc, _ = loss_acc(logits, yb)
            total_loss += loss * len(yb)
            total_acc += acc * len(yb)
            n += len(yb)
        return total_loss / n, total_acc / n

    # Training loop with early stopping on validation
    best_acc, best_epoch = 0.0, 0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward_batch(Xb)
            _, _, probs = loss_acc(logits, yb)
            grads = backward_batch(yb, probs, cache)
            update(params, grads)
        va_loss, va_acc = evaluate(X_va, y_va)
        if va_acc > best_acc:
            best_acc, best_epoch = va_acc, epoch + 1
            best_params = [p.copy() for p in params]
        # print(f"epoch {epoch+1}: val_acc={va_acc:.4f}", file=sys.stderr)

    # Retrain on full data for best_epoch epochs
    if best_params is not None:
        params = best_params
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for epoch in range(best_epoch):
            order = rng.permutation(n_all)
            for s in range(0, n_all, BATCH):
                idx = order[s:s+BATCH]
                Xb, yb = X_all[idx], y_all[idx]
                logits, cache = forward_batch(Xb)
                _, _, probs = loss_acc(logits, yb)
                grads = backward_batch(yb, probs, cache)
                update(params, grads)

    emb, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out = params

    # Pack weights: magic, d, E, H, C; then all float32 arrays in order
    magic = 0x47525531  # 'GRU1'
    out = struct.pack("<5i", magic, d, E, H, C)
    arrays = [emb, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, W_out, b_out]
    for arr in arrays:
        out += arr.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected floats: emb[256*E] + 3*(E*H + H*H + H) + H*C + C
    size_t exp_floats = 256*E + 3*(E*H + H*H + H) + H*C + C;
    if (nw != 20 + 4L*exp_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256*E;
    const float *W_z = p; p += E*H;
    const float *U_z = p; p += H*H;
    const float *b_z = p; p += H;
    const float *W_r = p; p += E*H;
    const float *U_r = p; p += H*H;
    const float *b_r = p; p += H;
    const float *W_h = p; p += E*H;
    const float *U_h = p; p += H*H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += H*C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_prev = calloc(H, sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *x_emb = emb + xi[step] * E;
            memcpy(h_prev, h, H * sizeof(float));

            // z = sigmoid(x*W_z + h_prev*U_z + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_z[e*H + j];
                for (int hh = 0; hh < H; hh++) sum += h_prev[hh] * U_z[hh*H + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(x*W_r + h_prev*U_r + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_r[e*H + j];
                for (int hh = 0; hh < H; hh++) sum += h_prev[hh] * U_r[hh*H + j];
                r[j] = sigmoidf(sum);
            }
            // h_tilde = tanh(x*W_h + (r*h_prev)*U_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int e = 0; e < E; e++) sum += x_emb[e] * W_h[e*H + j];
                for (int hh = 0; hh < H; hh++) sum += r[hh] * h_prev[hh] * U_h[hh*H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1-z)*h_prev + z*h_tilde
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h_prev[j] + z[j] * h_tilde[j];
            }
        }
        // logits = h * W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_out[j*C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(h_prev); free(z); free(r); free(h_tilde); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```