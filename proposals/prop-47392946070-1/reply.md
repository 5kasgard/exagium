```hypothesis
We propose "label-gru": a small GRU recurrent network that processes the 16‑byte sequence step‑by‑step.
Recurrence lets the model learn position‑invariant patterns and longer‑range dependencies that fixed‑context
n‑grams (like Kneser‑Ney) miss, while staying tiny (≈45k parameters for H=64) and fast at inference.
If dev accuracy does not exceed 0.52, the hypothesis that recurrence helps here is false.
```

```python
"""label-gru: GRU next‑character predictor from 16 bytes of context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Hyper‑parameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Exported weights: magic 0x47525531, d=16, H, C=65, D=H; float32 little‑endian arrays in order:
E[256,D], Wr[H,H+D], br[H], Wz[H,H+D], bz[H], Wn[H,H+D], bn[H], Wout[C,H], bout[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyper‑parameter grid for tuning (last 20% of train.in)
GRID_H = [32, 64, 96]
GRID_LR = [1e-3, 3e-3]
EPOCHS = 20
BATCH = 64
SEED_BASE = 12345

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def dsigmoid(y): return y * (1.0 - y)
def dtanh(y): return 1.0 - y * y

class GRU:
    def __init__(self, H, D, C, rng):
        self.H, self.D, self.C = H, D, C
        # Xavier initialization
        scale = math.sqrt(6.0 / (H + D))
        self.E = (rng.uniform(-scale, scale, (256, D))).astype(np.float32)
        self.Wr = (rng.uniform(-scale, scale, (H, H + D))).astype(np.float32)
        self.br = np.zeros(H, np.float32)
        self.Wz = (rng.uniform(-scale, scale, (H, H + D))).astype(np.float32)
        self.bz = np.zeros(H, np.float32)
        self.Wn = (rng.uniform(-scale, scale, (H, H + D))).astype(np.float32)
        self.bn = np.zeros(H, np.float32)
        self.Wout = (rng.uniform(-scale, scale, (C, H))).astype(np.float32)
        self.bout = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.E, self.Wr, self.br, self.Wz, self.bz, self.Wn, self.bn, self.Wout, self.bout]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):  # X: (N, 16) uint8
        N, T = X.shape
        h = np.zeros((N, self.H), np.float32)
        # Store intermediates for backward
        self.cache = {'h': [], 'r': [], 'z': [], 'n': [], 'concat': [], 'concat_n': []}
        for t in range(T):
            e = self.E[X[:, t]]                     # (N, D)
            concat = np.concatenate([h, e], axis=1) # (N, H+D)
            r = sigmoid(concat @ self.Wr.T + self.br)
            z = sigmoid(concat @ self.Wz.T + self.bz)
            concat_n = np.concatenate([r * h, e], axis=1)
            n = np.tanh(concat_n @ self.Wn.T + self.bn)
            h = (1 - z) * n + z * h
            self.cache['h'].append(h.copy())
            self.cache['r'].append(r)
            self.cache['z'].append(z)
            self.cache['n'].append(n)
            self.cache['concat'].append(concat)
            self.cache['concat_n'].append(concat_n)
        logits = h @ self.Wout.T + self.bout
        return logits

    def backward(self, X, y, logits):
        N, T = X.shape
        # dlogits: (N, C)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        dlogits = probs / N

        # Output layer gradients
        h_last = self.cache['h'][-1]
        dWout = dlogits.T @ h_last
        dbout = dlogits.sum(axis=0)
        dh = dlogits @ self.Wout

        # Gradients for GRU parameters
        dWr = np.zeros_like(self.Wr); dbr = np.zeros_like(self.br)
        dWz = np.zeros_like(self.Wz); dbz = np.zeros_like(self.bz)
        dWn = np.zeros_like(self.Wn); dbn = np.zeros_like(self.bn)
        dE = np.zeros_like(self.E)

        for t in reversed(range(T)):
            h = self.cache['h'][t]
            h_prev = self.cache['h'][t-1] if t > 0 else np.zeros_like(h)
            r = self.cache['r'][t]
            z = self.cache['z'][t]
            n = self.cache['n'][t]
            concat = self.cache['concat'][t]
            concat_n = self.cache['concat_n'][t]

            # dh comes from above and from next time step (already accumulated)
            dn = dh * (1 - z)
            dz = dh * (h_prev - n)
            dr = np.zeros_like(r)

            # Backprop through n = tanh(concat_n @ Wn.T + bn)
            dn_raw = dn * dtanh(n)
            dWn += dn_raw.T @ concat_n
            dbn += dn_raw.sum(axis=0)
            dconcat_n = dn_raw @ self.Wn
            dr += dconcat_n[:, :self.H] * h_prev
            dh += dconcat_n[:, :self.H] * r
            de_from_n = dconcat_n[:, self.H:]

            # Backprop through z = sigmoid(concat @ Wz.T + bz)
            dz_raw = dz * dsigmoid(z)
            dWz += dz_raw.T @ concat
            dbz += dz_raw.sum(axis=0)
            dconcat_z = dz_raw @ self.Wz
            dh += dconcat_z[:, :self.H]
            de_from_z = dconcat_z[:, self.H:]

            # Backprop through r = sigmoid(concat @ Wr.T + br)
            dr_raw = dr * dsigmoid(r)
            dWr += dr_raw.T @ concat
            dbr += dr_raw.sum(axis=0)
            dconcat_r = dr_raw @ self.Wr
            dh += dconcat_r[:, :self.H]
            de_from_r = dconcat_r[:, self.H:]

            # Accumulate embedding gradients
            e_idx = X[:, t]
            de = de_from_n + de_from_z + de_from_r
            np.add.at(dE, e_idx, de)

        grads = [dE, dWr, dbr, dWz, dbz, dWn, dbn, dWout, dbout]
        return grads

    def adam_step(self, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def accuracy(self, X, y):
        logits = self.forward(X)
        pred = logits.argmax(axis=1)
        return (pred == y).mean()

    def pack(self):
        # magic, d, H, C, D
        header = struct.pack("<5i", 0x47525531, 16, self.H, self.C, self.D)
        body = b""
        for p in self.params:
            body += p.astype("<f4").tobytes()
        return header + body

def train_eval(H, lr, Xtr, ytr, Xva, yva, seed):
    rng = np.random.default_rng(seed)
    model = GRU(H, H, 65, rng)
    n = len(Xtr)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            logits = model.forward(Xtr[idx])
            grads = model.backward(Xtr[idx], ytr[idx], logits)
            model.adam_step(grads, lr)
    return model.accuracy(Xva, yva), model

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Tuning split: last 20% in file order
    n_total = len(X)
    n_tune = n_total // 5
    Xtr, Xva = X[:-n_tune], X[-n_tune:]
    ytr, yva = y[:-n_tune], y[-n_tune:]

    best_acc, best_cfg, best_model = -1, None, None
    for i, H in enumerate(GRID_H):
        for j, lr in enumerate(GRID_LR):
            seed = SEED_BASE + i * len(GRID_LR) + j
            acc, model = train_eval(H, lr, Xtr, ytr, Xva, yva, seed)
            print(f"H={H} lr={lr:.0e} val_acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc, best_cfg, best_model = acc, (H, lr), model

    print(f"Best: H={best_cfg[0]} lr={best_cfg[1]:.0e} val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best config, fixed seed 1
    rng = np.random.default_rng(1)
    final_model = GRU(best_cfg[0], best_cfg[0], C, rng)
    n = len(X)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            logits = final_model.forward(X[idx])
            grads = final_model.backward(X[idx], y[idx], logits)
            final_model.adam_step(grads, best_cfg[1])

    open(sys.argv[4], "wb").write(final_model.pack())

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   uint32_t magic=0x47525531, d=16, H, C=65, D (=H)
 *   float32 E[256*D], Wr[H*(H+D)], br[H], Wz[H*(H+D)], bz[H], Wn[H*(H+D)], bn[H], Wout[C*H], bout[C] */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], D = hd[4];
    if (d != 16 || C != 65 || D != H) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t expected = 20
        + 256 * D
        + 3 * (H * (H + D) + H)
        + C * H + C;
    if (nw != (long)expected * 4) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected*4); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E   = p; p += 256 * D;
    const float *Wr  = p; p += H * (H + D);
    const float *br  = p; p += H;
    const float *Wz  = p; p += H * (H + D);
    const float *bz  = p; p += H;
    const float *Wn  = p; p += H * (H + D);
    const float *bn  = p; p += H;
    const float *Wout = p; p += C * H;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *concat = malloc((H + D) * sizeof(float));
    float *concat_n = malloc((H + D) * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *n = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = E + xi[t] * D;
            /* concat = [h, e] */
            memcpy(concat, h, H * sizeof(float));
            memcpy(concat + H, e, D * sizeof(float));
            /* r = sigmoid(Wr @ concat + br) */
            for (int u = 0; u < H; u++) {
                float sum = br[u];
                const float *w = Wr + u * (H + D);
                for (int v = 0; v < H + D; v++) sum += w[v] * concat[v];
                r[u] = sigmoid(sum);
            }
            /* z = sigmoid(Wz @ concat + bz) */
            for (int u = 0; u < H; u++) {
                float sum = bz[u];
                const float *w = Wz + u * (H + D);
                for (int v = 0; v < H + D; v++) sum += w[v] * concat[v];
                z[u] = sigmoid(sum);
            }
            /* concat_n = [r * h, e] */
            for (int u = 0; u < H; u++) concat_n[u] = r[u] * h[u];
            memcpy(concat_n + H, e, D * sizeof(float));
            /* n = tanh(Wn @ concat_n + bn) */
            for (int u = 0; u < H; u++) {
                float sum = bn[u];
                const float *w = Wn + u * (H + D);
                for (int v = 0; v < H + D; v++) sum += w[v] * concat_n[v];
                n[u] = tanh_f(sum);
            }
            /* h = (1 - z) * n + z * h */
            for (int u = 0; u < H; u++) h[u] = (1 - z[u]) * n[u] + z[u] * h[u];
        }
        /* logits = Wout @ h + bout */
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            const float *w = Wout + c * H;
            for (int u = 0; u < H; u++) sum += w[u] * h[u];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```