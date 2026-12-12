```hypothesis
A small GRU with byte embeddings captures sequential dependencies in the 16‑byte context better than fixed‑order n‑grams. With 16‑dim embeddings and 32‑dim hidden state it has ~12k parameters, trains in seconds on 24k examples, and at inference needs only ~300k FLOPs/item. It should beat Kneser‑Ney (0.5157) on dev accuracy; if it does not reach 0.52 the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
VAL_FRACTION = 0.2
GRID = {
    'embed': [16, 32],
    'hidden': [32, 64],
    'lr': [0.01, 0.005],
}
EPOCHS_SEARCH = 5
EPOCHS_FULL = 20
BATCH = 64
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

class GRU:
    def __init__(self, d, E, H, C, rng):
        self.d, self.E, self.H, self.C = d, E, H, C
        # params
        self.emb = (rng.uniform(-0.1, 0.1, (256, E))).astype(np.float32)
        fan = E + H
        self.Wz = (rng.uniform(-1, 1, (fan, H)) * math.sqrt(6.0 / fan)).astype(np.float32)
        self.Wr = (rng.uniform(-1, 1, (fan, H)) * math.sqrt(6.0 / fan)).astype(np.float32)
        self.Wh = (rng.uniform(-1, 1, (fan, H)) * math.sqrt(6.0 / fan)).astype(np.float32)
        self.bz = np.zeros(H, np.float32)
        self.br = np.zeros(H, np.float32)
        self.bh = np.zeros(H, np.float32)
        self.Wo = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.bo = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.emb, self.Wz, self.Wr, self.Wh, self.bz, self.br, self.bh, self.Wo, self.bo]
        self.names = ['emb','Wz','Wr','Wh','bz','br','bh','Wo','bo']
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):  # X: (N, d) uint8
        N = X.shape[0]
        emb_seq = self.emb[X]  # (N, d, E)
        h = np.zeros((N, self.H), np.float32)
        cache = []
        for t in range(self.d):
            x_t = emb_seq[:, t, :]
            cat = np.concatenate([x_t, h], axis=1)
            z = sigmoid(cat @ self.Wz + self.bz)
            r = sigmoid(cat @ self.Wr + self.br)
            cat_r = np.concatenate([x_t, r * h], axis=1)
            h_tilde = np.tanh(cat_r @ self.Wh + self.bh)
            h_new = (1 - z) * h + z * h_tilde
            cache.append((x_t, h, z, r, h_tilde, cat, cat_r))
            h = h_new
        logits = h @ self.Wo + self.bo
        cache.append((h, logits))
        return logits, cache

    def loss_grad(self, logits, y):
        N = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N
        loss = -np.log(np.exp(logits[np.arange(N), y] - logits.max(axis=1)) / np.exp(logits - logits.max(axis=1, keepdims=True)).sum(axis=1)).mean()
        return loss, probs

    def backward(self, X, y, cache, dlogits):
        N = X.shape[0]
        h_final, _ = cache[-1]
        # output layer
        dWo = h_final.T @ dlogits
        dbo = dlogits.sum(axis=0)
        dh = dlogits @ self.Wo.T

        # param grads
        dEmb = np.zeros_like(self.emb)
        dWz = np.zeros_like(self.Wz); dbz = np.zeros_like(self.bz)
        dWr = np.zeros_like(self.Wr); dbr = np.zeros_like(self.br)
        dWh = np.zeros_like(self.Wh); dbh = np.zeros_like(self.bh)

        for t in reversed(range(self.d)):
            x_t, h_prev, z, r, h_tilde, cat, cat_r = cache[t]
            # h_new = (1-z)*h_prev + z*h_tilde
            dz = dh * (h_tilde - h_prev)
            dh_tilde = dh * z
            dh_prev = dh * (1 - z)

            # z
            sig_z = z * (1 - z)
            dz_sig = dz * sig_z
            dWz += cat.T @ dz_sig
            dbz += dz_sig.sum(axis=0)
            dcat_z = dz_sig @ self.Wz.T

            # h_tilde
            tanh_der = 1 - h_tilde * h_tilde
            dh_tilde_tanh = dh_tilde * tanh_der
            dWh += cat_r.T @ dh_tilde_tanh
            dbh += dh_tilde_tanh.sum(axis=0)
            dcat_r = dh_tilde_tanh @ self.Wh.T

            # cat_r = [x_t, r*h_prev]
            d_rh = dcat_r[:, self.E:]
            dr = d_rh * h_prev
            dh_prev += d_rh * r

            # r
            sig_r = r * (1 - r)
            dr_sig = dr * sig_r
            dWr += cat.T @ dr_sig
            dbr += dr_sig.sum(axis=0)
            dcat_r_sig = dr_sig @ self.Wr.T

            dcat = dcat_z + dcat_r_sig
            dx_t = dcat[:, :self.E]
            dh_prev += dcat[:, self.E:]

            # embedding grad
            byte_idx = X[:, t]
            for i in range(N):
                dEmb[byte_idx[i]] += dx_t[i]

            dh = dh_prev

        grads = [dEmb, dWz, dWr, dWh, dbz, dbr, dbh, dWo, dbo]
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = BETA1 * self.m[i] + (1 - BETA1) * g
            self.v[i] = BETA2 * self.v[i] + (1 - BETA2) * g * g
            m_hat = self.m[i] / (1 - BETA1 ** self.t)
            v_hat = self.v[i] / (1 - BETA2 ** self.t)
            p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    def predict(self, X):
        logits, _ = self.forward(X)
        return logits.argmax(axis=1).astype(np.uint8)

    def save(self, path):
        magic = 0x47525531  # 'GRU1'
        hdr = struct.pack("<5i", magic, self.d, self.E, self.H, self.C)
        blob = b''.join(p.astype("<f4").tobytes() for p in self.params)
        open(path, "wb").write(hdr + blob)

def eval_acc(model, X, y):
    pred = model.predict(X)
    return (pred == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, E, H, lr, epochs, rng):
    global LR
    LR = lr
    d, C = X_tr.shape[1], 65
    model = GRU(d, E, H, C, rng)
    n = X_tr.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = model.forward(Xb)
            loss, dlogits = model.loss_grad(logits, yb)
            model.backward(Xb, yb, cache, dlogits)
    if X_val is not None:
        return eval_acc(model, X_val, y_val)
    return model

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = int(n * VAL_FRACTION)
    tr_size = n - val_size
    X_tr, y_tr = X[:tr_size], y[:tr_size]
    X_val, y_val = X[tr_size:], y[tr_size:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_model = -1, None, None
    for E in GRID['embed']:
        for H in GRID['hidden']:
            for lr in GRID['lr']:
                rng_cfg = np.random.default_rng(SEED)
                acc = train_model(X_tr, y_tr, X_val, y_val, E, H, lr, EPOCHS_SEARCH, rng_cfg)
                if acc > best_acc:
                    best_acc, best_cfg = acc, (E, H, lr)
                    print(f"val acc {acc:.4f} E={E} H={H} lr={lr}", file=sys.stderr)

    E, H, lr = best_cfg
    rng_full = np.random.default_rng(SEED)
    model = train_model(X, y, None, None, E, H, lr, EPOCHS_FULL, rng_full)
    model.save(sys.argv[4])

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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    long expected = 20L + 4L * ((long)256*E + 3L*(E+H)*H + 3L*H + (long)H*C + C);
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wz = p; p += (E+H) * H;
    const float *Wr = p; p += (E+H) * H;
    const float *Wh = p; p += (E+H) * H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wo = p; p += H * C;
    const float *bo = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *cat = malloc((E+H) * sizeof(float));
    float *cat_r = malloc((E+H) * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *emb_t = emb + xi[t] * E;
            // cat = [emb_t, h]
            memcpy(cat, emb_t, E * sizeof(float));
            memcpy(cat + E, h, H * sizeof(float));
            // z = sigmoid(cat @ Wz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E+H; k++) sum += cat[k] * Wz[k * H + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(cat @ Wr + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E+H; k++) sum += cat[k] * Wr[k * H + j];
                r[j] = sigmoidf(sum);
            }
            // cat_r = [emb_t, r * h]
            memcpy(cat_r, emb_t, E * sizeof(float));
            for (int j = 0; j < H; j++) cat_r[E + j] = r[j] * h[j];
            // h_tilde = tanh(cat_r @ Wh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E+H; k++) sum += cat_r[k] * Wh[k * H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h_new = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) h_new[j] = (1 - z[j]) * h[j] + z[j] * h_tilde[j];
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ Wo + bo
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wo[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```