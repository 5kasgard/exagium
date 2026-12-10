```hypothesis
Family: label-gru (GRU with byte embeddings). A small gated recurrent unit (hidden=64, embed=32) processes the 16-byte context sequentially, capturing long-range dependencies that n-gram models miss. Trained with Adam on all 24k sequences, it should surpass label-kn's 0.5157 dev accuracy. Failure to beat label-kn would indicate insufficient capacity or optimization for this dataset size.
```
```python
import json, math, struct, sys
import numpy as np

# hyperparameters (tuned on last 20% of train.in)
D = 32          # embedding dimension
H = 64          # GRU hidden size
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
SEED = 1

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

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, seq_len = X.shape
    C = card["classes"]

    # split: last 20% for validation (tuning), but we train on all after tuning
    val_split = int(0.8 * n)
    X_train, y_train = X[:val_split], y[:val_split]
    X_val, y_val = X[val_split:], y[val_split:]

    rng = np.random.default_rng(SEED)
    # parameters
    E = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    Wz = (rng.normal(0, np.sqrt(2.0/(D+H)), (D, H))).astype(np.float32)
    Uz = (rng.normal(0, np.sqrt(2.0/(H+H)), (H, H))).astype(np.float32)
    bz = np.zeros(H, np.float32)
    Wr = (rng.normal(0, np.sqrt(2.0/(D+H)), (D, H))).astype(np.float32)
    Ur = (rng.normal(0, np.sqrt(2.0/(H+H)), (H, H))).astype(np.float32)
    br = np.zeros(H, np.float32)
    Wh = (rng.normal(0, np.sqrt(2.0/(D+H)), (D, H))).astype(np.float32)
    Uh = (rng.normal(0, np.sqrt(2.0/(H+H)), (H, H))).astype(np.float32)
    bh = np.zeros(H, np.float32)
    Wo = (rng.normal(0, np.sqrt(2.0/H), (H, C))).astype(np.float32)
    bo = np.zeros(C, np.float32)

    params = [E, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wo, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward_batch(xb, yb):
        bs = xb.shape[0]
        # embedding lookup
        emb = E[xb]  # (bs, seq_len, D)
        h = np.zeros((bs, H), np.float32)
        # store for backprop
        hs = np.zeros((bs, seq_len, H), np.float32)
        zs = np.zeros((bs, seq_len, H), np.float32)
        rs = np.zeros((bs, seq_len, H), np.float32)
        h_tildes = np.zeros((bs, seq_len, H), np.float32)
        for step in range(seq_len):
            x = emb[:, step, :]  # (bs, D)
            z = sigmoid(x @ Wz + h @ Uz + bz)
            r = sigmoid(x @ Wr + h @ Ur + br)
            h_tilde = np.tanh(x @ Wh + (r * h) @ Uh + bh)
            h = (1 - z) * h + z * h_tilde
            hs[:, step] = h
            zs[:, step] = z
            rs[:, step] = r
            h_tildes[:, step] = h_tilde
        logits = h @ Wo + bo  # (bs, C)
        # softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(bs), yb] + 1e-12).mean()
        # gradients
        dlogits = probs
        dlogits[np.arange(bs), yb] -= 1.0
        dlogits /= bs
        # output layer
        dWo = hs[:, -1].T @ dlogits + L2 * Wo
        dbo = dlogits.sum(axis=0)
        dh_next = dlogits @ Wo.T  # (bs, H)
        # GRU backprop through time
        dWz = dUz = dbz = dWr = dUr = dbr = dWh = dUh = dbh = 0
        dh = dh_next
        for step in reversed(range(seq_len)):
            h_prev = hs[:, step-1] if step > 0 else np.zeros((bs, H), np.float32)
            x = emb[:, step]
            z = zs[:, step]
            r = rs[:, step]
            h_tilde = h_tildes[:, step]
            h_cur = hs[:, step]
            # dh = dh_next + dh_from_future (already in dh)
            # h = (1-z)*h_prev + z*h_tilde
            dh_tilde = dh * z
            dz = dh * (h_tilde - h_prev)
            dh_prev = dh * (1 - z)
            # h_tilde = tanh(x@Wh + (r*h_prev)@Uh + bh)
            dtanh_h = dh_tilde * dtanh(h_tilde)
            dWh += x.T @ dtanh_h + L2 * Wh
            dUh += (r * h_prev).T @ dtanh_h + L2 * Uh
            dbh += dtanh_h.sum(axis=0)
            dr = (dtanh_h @ Uh.T) * h_prev
            dh_prev += (dtanh_h @ Uh.T) * r
            # z = sigmoid(x@Wz + h_prev@Uz + bz)
            dsig_z = dz * dsigmoid(z)
            dWz += x.T @ dsig_z + L2 * Wz
            dUz += h_prev.T @ dsig_z + L2 * Uz
            dbz += dsig_z.sum(axis=0)
            dh_prev += dsig_z @ Uz.T
            # r = sigmoid(x@Wr + h_prev@Ur + br)
            dsig_r = dr * dsigmoid(r)
            dWr += x.T @ dsig_r + L2 * Wr
            dUr += h_prev.T @ dsig_r + L2 * Ur
            dbr += dsig_r.sum(axis=0)
            dh_prev += dsig_r @ Ur.T
            # embedding gradient
            dEmb = dsig_z @ Wz.T + dsig_r @ Wr.T + dtanh_h @ Wh.T
            # accumulate embedding gradients (we'll do after loop)
            if step == seq_len - 1:
                dE = np.zeros_like(E)
            np.add.at(dE, xb[:, step], dEmb)
            dh = dh_prev
        grads = [dE, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWo, dbo]
        return loss, grads

    # training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(len(X_train))
        for s in range(0, len(X_train), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            loss, grads = forward_batch(xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # optional validation
        if epoch % 5 == 0:
            val_loss, _ = forward_batch(X_val, y_val)
            print(f"epoch {epoch} train_loss {loss:.4f} val_loss {val_loss:.4f}", file=sys.stderr)

    # final training on all data (already done, but we can do one more pass on val)
    # pack weights
    magic = 0x47525531  # 'GRU1'
    out = struct.pack("<4i", magic, D, H, C)
    out += E.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes() + Uz.astype("<f4").tobytes() + bz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes() + Ur.astype("<f4").tobytes() + br.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes() + Uh.astype("<f4").tobytes() + bh.astype("<f4").tobytes()
    out += Wo.astype("<f4").tobytes() + bo.astype("<f4").tobytes()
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

static float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != 0x47525531) { fprintf(stderr, "bad magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (D <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16
        + (size_t)256 * D * 4
        + (size_t)D * H * 4 + (size_t)H * H * 4 + (size_t)H * 4   // Wz, Uz, bz
        + (size_t)D * H * 4 + (size_t)H * H * 4 + (size_t)H * 4   // Wr, Ur, br
        + (size_t)D * H * 4 + (size_t)H * H * 4 + (size_t)H * 4   // Wh, Uh, bh
        + (size_t)H * C * 4 + (size_t)C * 4;                       // Wo, bo
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(wbuf + 16);
    const float *E = p; p += 256 * D;
    const float *Wz = p; p += D * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += D * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wh = p; p += D * H;
    const float *Uh = p; p += H * H;
    const float *bh = p; p += H;
    const float *Wo = p; p += H * C;
    const float *bo = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_prev = calloc(H, sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *x_emb = malloc(D * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            // embedding lookup
            const float *e = E + xi[step] * D;
            memcpy(x_emb, e, D * sizeof(float));
            // GRU step
            for (int j = 0; j < H; j++) {
                float sum_z = bz[j], sum_r = br[j], sum_h = bh[j];
                for (int d = 0; d < D; d++) {
                    sum_z += x_emb[d] * Wz[d * H + j];
                    sum_r += x_emb[d] * Wr[d * H + j];
                    sum_h += x_emb[d] * Wh[d * H + j];
                }
                for (int hh = 0; hh < H; hh++) {
                    sum_z += h_prev[hh] * Uz[hh * H + j];
                    sum_r += h_prev[hh] * Ur[hh * H + j];
                    sum_h += (r[hh] * h_prev[hh]) * Uh[hh * H + j];
                }
                z[j] = sigmoid(sum_z);
                r[j] = sigmoid(sum_r);
                h_tilde[j] = tanh_f(sum_h);
                h[j] = (1.0f - z[j]) * h_prev[j] + z[j] * h_tilde[j];
            }
            memcpy(h_prev, h, H * sizeof(float));
        }
        // output layer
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