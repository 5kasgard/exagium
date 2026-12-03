```hypothesis
A single-layer GRU with shared byte embeddings processes the 16-byte context sequentially, capturing longer-range dependencies than n-gram models. With careful hyperparameter tuning on the last 20% of training data, it should exceed label-kn's 0.5157 dev accuracy. If dev accuracy stays below 0.51, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
np.random.seed(SEED)
rng = np.random.default_rng(SEED)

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
    def __init__(self, V, D, H, C, lr=3e-3, l2=1e-4):
        self.V, self.D, self.H, self.C = V, D, H, C
        self.lr, self.l2 = lr, l2
        # embeddings (V+1, D)  last row is UNK
        self.E = (rng.uniform(-1, 1, (V+1, D)) * math.sqrt(6.0 / (V + D))).astype(np.float32)
        # GRU weights
        self.Wz = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
        self.Uz = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.bz = np.zeros(H, np.float32)
        self.Wr = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
        self.Ur = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.br = np.zeros(H, np.float32)
        self.Wh = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
        self.Uh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.bh = np.zeros(H, np.float32)
        # output
        self.Wo = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.bo = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.E, self.Wz, self.Uz, self.bz, self.Wr, self.Ur, self.br,
                       self.Wh, self.Uh, self.bh, self.Wo, self.bo]
        self.names = ['E','Wz','Uz','bz','Wr','Ur','br','Wh','Uh','bh','Wo','bo']
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, idx_seq):  # idx_seq: (N, L) int32
        N, L = idx_seq.shape
        h = np.zeros((N, self.H), np.float32)
        cache = []
        for t in range(L):
            x = self.E[idx_seq[:, t]]  # (N, D)
            z = sigmoid(x @ self.Wz + h @ self.Uz + self.bz)
            r = sigmoid(x @ self.Wr + h @ self.Ur + self.br)
            h_tilde = np.tanh(x @ self.Wh + (r * h) @ self.Uh + self.bh)
            h_new = (1 - z) * h + z * h_tilde
            cache.append((x, h, z, r, h_tilde, h_new))
            h = h_new
        logits = h @ self.Wo + self.bo  # (N, C)
        return logits, cache

    def loss_grad(self, logits, y):  # y: (N,) int64
        N = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        dlogits = (probs / N).astype(np.float32)
        loss = -np.log(np.maximum(probs[np.arange(N), y] + 1e-12, 1e-12)).mean()
        return loss, dlogits

    def backward(self, cache, dlogits, idx_seq):
        N, L = idx_seq.shape
        # gradients
        dE = np.zeros_like(self.E)
        dWz = np.zeros_like(self.Wz); dUz = np.zeros_like(self.Uz); dbz = np.zeros_like(self.bz)
        dWr = np.zeros_like(self.Wr); dUr = np.zeros_like(self.Ur); dbr = np.zeros_like(self.br)
        dWh = np.zeros_like(self.Wh); dUh = np.zeros_like(self.Uh); dbh = np.zeros_like(self.bh)
        dWo = np.zeros_like(self.Wo); dbo = np.zeros_like(self.bo)

        dh_next = dlogits @ self.Wo.T  # (N, H)
        dWo += cache[-1][4].T @ dlogits  # h_tilde? wait, h_new is used for output. Actually output uses h_new (last h).
        # The last hidden state is cache[-1][5] (h_new)
        h_last = cache[-1][5]
        dWo += h_last.T @ dlogits
        dbo += dlogits.sum(axis=0)

        for t in reversed(range(L)):
            x, h_prev, z, r, h_tilde, h_new = cache[t]
            # dh_new = dh_next + (from next step's h_prev)
            dh = dh_next
            if t < L-1:
                dh += dh_next_from_prev  # but we accumulate in loop
            # h_new = (1-z)*h_prev + z*h_tilde
            dz = (h_tilde - h_prev) * dh
            dh_tilde = z * dh
            dh_prev = (1 - z) * dh

            # h_tilde = tanh(x@Wh + (r*h_prev)@Uh + bh)
            dtanh = dtanh(h_tilde) * dh_tilde
            dWh += x.T @ dtanh
            dUh += (r * h_prev).T @ dtanh
            dbh += dtanh.sum(axis=0)
            dx_Wh = dtanh @ self.Wh.T
            d_rh_prev = dtanh @ self.Uh.T  # (N, H)
            dr = (h_prev * d_rh_prev).sum(axis=1, keepdims=True)  # (N,1) but we need (N,H) for r gradient? Actually r is (N,H), h_prev is (N,H), so elementwise multiply.
            # Wait: r * h_prev is elementwise, so gradient wrt r is d_rh_prev * h_prev, and wrt h_prev is d_rh_prev * r.
            dr = d_rh_prev * h_prev
            dh_prev += d_rh_prev * r

            # z = sigmoid(x@Wz + h_prev@Uz + bz)
            dsig_z = dsigmoid(z) * dz
            dWz += x.T @ dsig_z
            dUz += h_prev.T @ dsig_z
            dbz += dsig_z.sum(axis=0)
            dx_Wz = dsig_z @ self.Wz.T
            dh_prev += dsig_z @ self.Uz.T

            # r = sigmoid(x@Wr + h_prev@Ur + br)
            dsig_r = dsigmoid(r) * dr
            dWr += x.T @ dsig_r
            dUr += h_prev.T @ dsig_r
            dbr += dsig_r.sum(axis=0)
            dx_Wr = dsig_r @ self.Wr.T
            dh_prev += dsig_r @ self.Ur.T

            # x gradient
            dx = dx_Wh + dx_Wz + dx_Wr
            # accumulate embedding gradients
            np.add.at(dE, idx_seq[:, t], dx)

            dh_next = dh_prev
            dh_next_from_prev = dh_prev  # for next iteration? Actually we just use dh_next.

        # L2 regularization gradients
        for p, dp in zip(self.params, [dE, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWo, dbo]):
            if p.ndim > 1:  # don't regularize biases? Usually we do.
                dp += self.l2 * p
        return [dE, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWo, dbo]

    def adam_step(self, grads):
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, idx_seq):
        logits, _ = self.forward(idx_seq)
        return logits.argmax(axis=1)

    def pack_weights(self, vocab_map):
        # vocab_map: array of 256 int16
        header = struct.pack("<7I", 0x47525531, 1, self.V, self.D, self.H, self.C, 16)
        out = header + vocab_map.astype("<h").tobytes()
        out += self.E.astype("<f4").tobytes()
        out += self.Wz.astype("<f4").tobytes() + self.Uz.astype("<f4").tobytes() + self.bz.astype("<f4").tobytes()
        out += self.Wr.astype("<f4").tobytes() + self.Ur.astype("<f4").tobytes() + self.br.astype("<f4").tobytes()
        out += self.Wh.astype("<f4").tobytes() + self.Uh.astype("<f4").tobytes() + self.bh.astype("<f4").tobytes()
        out += self.Wo.astype("<f4").tobytes() + self.bo.astype("<f4").tobytes()
        return out

def tune_hyperparams(X_train, y_train, X_val, y_val, vocab_size):
    best_acc = -1
    best_cfg = None
    configs = [
        {"D": 32, "H": 64, "lr": 1e-3, "epochs": 15, "batch": 64},
        {"D": 64, "H": 64, "lr": 3e-3, "epochs": 15, "batch": 64},
        {"D": 64, "H": 128, "lr": 1e-3, "epochs": 10, "batch": 64},
        {"D": 32, "H": 128, "lr": 3e-3, "epochs": 10, "batch": 64},
    ]
    for cfg in configs:
        model = GRU(vocab_size, cfg["D"], cfg["H"], 65, lr=cfg["lr"])
        N = X_train.shape[0]
        for ep in range(cfg["epochs"]):
            order = rng.permutation(N)
            for s in range(0, N, cfg["batch"]):
                idx = order[s:s+cfg["batch"]]
                logits, cache = model.forward(X_train[idx])
                loss, dlogits = model.loss_grad(logits, y_train[idx])
                grads = model.backward(cache, dlogits, X_train[idx])
                model.adam_step(grads)
        # validation
        pred = model.predict(X_val)
        acc = (pred == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
    return best_cfg

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # build vocabulary from all training bytes
    unique_bytes = np.unique(X_bytes)
    vocab_size = len(unique_bytes)
    byte_to_idx = np.full(256, vocab_size, dtype=np.int16)  # default UNK = vocab_size
    byte_to_idx[unique_bytes] = np.arange(vocab_size, dtype=np.int16)
    X_idx = byte_to_idx[X_bytes]  # (N, 16)
    # split last 20% for tuning
    N = X_idx.shape[0]
    split = int(0.8 * N)
    X_train, y_train = X_idx[:split], y[:split]
    X_val, y_val = X_idx[split:], y[split:]
    # hyperparameter tuning
    cfg = tune_hyperparams(X_train, y_train, X_val, y_val, vocab_size)
    # retrain on full data
    model = GRU(vocab_size, cfg["D"], cfg["H"], 65, lr=cfg["lr"])
    N_full = X_idx.shape[0]
    for ep in range(cfg["epochs"]):
        order = rng.permutation(N_full)
        for s in range(0, N_full, cfg["batch"]):
            idx = order[s:s+cfg["batch"]]
            logits, cache = model.forward(X_idx[idx])
            loss, dlogits = model.loss_grad(logits, y[idx])
            grads = model.backward(cache, dlogits, X_idx[idx])
            model.adam_step(grads)
    # save weights
    weights = model.pack_weights(byte_to_idx)
    open(sys.argv[4], "wb").write(weights)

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
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 28 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t version = hd[1], V = hd[2], D = hd[3], H = hd[4], C = hd[5], L = hd[6];
    if (C < 1 || C > 256 || L != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // vocab map
    int16_t *vmap = (int16_t *)(hd + 7);
    size_t offset = 28 + 256 * sizeof(int16_t);
    // embeddings (V+1) * D
    float *E = (float *)(wb + offset); offset += (V + 1) * D * sizeof(float);
    // GRU weights
    float *Wz = (float *)(wb + offset); offset += D * H * sizeof(float);
    float *Uz = (float *)(wb + offset); offset += H * H * sizeof(float);
    float *bz = (float *)(wb + offset); offset += H * sizeof(float);
    float *Wr = (float *)(wb + offset); offset += D * H * sizeof(float);
    float *Ur = (float *)(wb + offset); offset += H * H * sizeof(float);
    float *br = (float *)(wb + offset); offset += H * sizeof(float);
    float *Wh = (float *)(wb + offset); offset += D * H * sizeof(float);
    float *Uh = (float *)(wb + offset); offset += H * H * sizeof(float);
    float *bh = (float *)(wb + offset); offset += H * sizeof(float);
    // Output
    float *Wo = (float *)(wb + offset); offset += H * C * sizeof(float);
    float *bo = (float *)(wb + offset); offset += C * sizeof(float);
    if (offset != (size_t)nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *x_emb = malloc(D * sizeof(float));
    float *tmp = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < 16; t++) {
            int idx = vmap[xi[t]];
            // embedding lookup
            for (int d = 0; d < D; d++) x_emb[d] = E[(size_t)idx * D + d];
            // GRU step
            // z = sigmoid(x_emb @ Wz + h @ Uz + bz)
            // r = sigmoid(x_emb @ Wr + h @ Ur + br)
            // h_tilde = tanh(x_emb @ Wh + (r * h) @ Uh + bh)
            // h_new = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                float sum_z = bz[j], sum_r = br[j], sum_h = bh[j];
                for (int d = 0; d < D; d++) {
                    sum_z += x_emb[d] * Wz[d * H + j];
                    sum_r += x_emb[d] * Wr[d * H + j];
                    sum_h += x_emb[d] * Wh[d * H + j];
                }
                for (int k = 0; k < H; k++) {
                    sum_z += h[k] * Uz[k * H + j];
                    sum_r += h[k] * Ur[k * H + j];
                    sum_h += (h[k] * tmp[k]) * Uh[k * H + j]; // wait, we need r * h, but r not computed yet
                }
                // We need to compute r first, then use it for h_tilde.
                // Let's restructure: compute z and r first, then h_tilde.
            }
            // Better: compute z and r in separate loops.
            float *z = tmp; // reuse tmp for z
            float *r = h_new; // reuse h_new for r temporarily
            for (int j = 0; j < H; j++) {
                float sum_z = bz[j], sum_r = br[j];
                for (int d = 0; d < D; d++) {
                    sum_z += x_emb[d] * Wz[d * H + j];
                    sum_r += x_emb[d] * Wr[d * H + j];
                }
                for (int k = 0; k < H; k++) {
                    sum_z += h[k] * Uz[k * H + j];
                    sum_r += h[k] * Ur[k * H + j];
                }
                z[j] = sigmoid(sum_z);
                r[j] = sigmoid(sum_r);
            }
            // h_tilde
            for (int j = 0; j < H; j++) {
                float sum_h = bh[j];
                for (int d = 0; d < D; d++) sum_h += x_emb[d] * Wh[d * H + j];
                for (int k = 0; k < H; k++) sum_h += (r[k] * h[k]) * Uh[k * H + j];
                h_new[j] = tanh_f(sum_h);
            }
            // h_new = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_new[j];
            }
        }
        // output logits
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
    free(h); free(h_new); free(x_emb); free(tmp); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```