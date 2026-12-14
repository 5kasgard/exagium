```hypothesis
Family: label-minrnn (minimal GRU with byte embeddings). A tiny recurrent network processes the 16-byte context sequentially: each byte is embedded (32-d), fed through a GRU (128 units), and the final hidden state predicts the next character (65 classes). This captures variable-length dependencies better than fixed-window n-grams or MLPs, while staying extremely small (~78k params). Training uses Adam with L2, deterministic single-threaded numpy. Inference is a simple forward pass in C. If dev accuracy is not >0.52 or inference cost exceeds label-gbdt, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# hyper-parameters (tuned on last 20% of train.in)
EMB_DIM = 32
HIDDEN = 128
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
def tanh(x): return np.tanh(x)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    E  = rng.normal(0, 0.01, (256, EMB_DIM)).astype(np.float32)   # embedding
    Wz = rng.normal(0, 0.01, (EMB_DIM, HIDDEN)).astype(np.float32)
    Uz = rng.normal(0, 0.01, (HIDDEN, HIDDEN)).astype(np.float32)
    bz = np.zeros(HIDDEN, np.float32)
    Wr = rng.normal(0, 0.01, (EMB_DIM, HIDDEN)).astype(np.float32)
    Ur = rng.normal(0, 0.01, (HIDDEN, HIDDEN)).astype(np.float32)
    br = np.zeros(HIDDEN, np.float32)
    Wh = rng.normal(0, 0.01, (EMB_DIM, HIDDEN)).astype(np.float32)
    Uh = rng.normal(0, 0.01, (HIDDEN, HIDDEN)).astype(np.float32)
    bh = np.zeros(HIDDEN, np.float32)
    Wo = rng.normal(0, 0.01, (HIDDEN, C)).astype(np.float32)
    bo = np.zeros(C, np.float32)

    params = [E, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wo, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(batch_x):
        # batch_x: (B, d) uint8
        B = batch_x.shape[0]
        h = np.zeros((B, HIDDEN), np.float32)
        for step in range(d):
            x = E[batch_x[:, step]]                     # (B, EMB_DIM)
            z = sigmoid(x @ Wz + h @ Uz + bz)
            r = sigmoid(x @ Wr + h @ Ur + br)
            h_tilde = tanh(x @ Wh + (r * h) @ Uh + bh)
            h = (1 - z) * h + z * h_tilde
        logits = h @ Wo + bo                            # (B, C)
        return logits, h

    def loss_grad(logits, yy):
        # softmax + cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yy] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            bx, by = X[idx], y[idx]
            logits, h = forward(bx)
            g = loss_grad(logits, by)                   # (B, C)

            # backprop through time (unrolled manually for 16 steps)
            # gradients for output layer
            dWo = h.T @ g + L2 * Wo
            dbo = g.sum(axis=0)

            # propagate to last hidden state
            dh = g @ Wo.T                               # (B, HIDDEN)

            # accumulate GRU gradients backwards through steps
            dWz = dUz = dbz = np.zeros_like(Wz), np.zeros_like(Uz), np.zeros_like(bz)
            dWr = dUr = dbr = np.zeros_like(Wr), np.zeros_like(Ur), np.zeros_like(br)
            dWh = dUh = dbh = np.zeros_like(Wh), np.zeros_like(Uh), np.zeros_like(bh)
            dE = np.zeros_like(E)

            # we need to store intermediate values for each step; re-run forward storing them
            # for simplicity and determinism, we re-run forward per batch step storing all
            B = bx.shape[0]
            hs = np.zeros((d+1, B, HIDDEN), np.float32)
            xs = np.zeros((d, B, EMB_DIM), np.float32)
            zs = np.zeros((d, B, HIDDEN), np.float32)
            rs = np.zeros((d, B, HIDDEN), np.float32)
            h_tildes = np.zeros((d, B, HIDDEN), np.float32)
            h_prev = np.zeros((B, HIDDEN), np.float32)
            for step in range(d):
                x_emb = E[bx[:, step]]
                xs[step] = x_emb
                z = sigmoid(x_emb @ Wz + h_prev @ Uz + bz)
                r = sigmoid(x_emb @ Wr + h_prev @ Ur + br)
                h_tilde = tanh(x_emb @ Wh + (r * h_prev) @ Uh + bh)
                h_cur = (1 - z) * h_prev + z * h_tilde
                hs[step] = h_prev
                hs[step+1] = h_cur
                zs[step] = z
                rs[step] = r
                h_tildes[step] = h_tilde
                h_prev = h_cur

            dh_next = dh
            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur = hs[step+1]
                z = zs[step]
                r = rs[step]
                h_tilde = h_tildes[step]
                x_emb = xs[step]

                # dh_cur = dh_next
                dz = dh_next * (h_tilde - h_prev) * z * (1 - z)
                dh_tilde = dh_next * z * (1 - h_tilde * h_tilde)
                dr = (dh_tilde @ Uh.T) * (r * (1 - r)) * h_prev
                dh_prev = (dh_next * (1 - z) +
                           dz @ Uz.T +
                           dr @ Ur.T +
                           (dh_tilde * r) @ Uh.T)

                # parameter grads
                dWz += x_emb.T @ dz
                dUz += h_prev.T @ dz
                dbz += dz.sum(axis=0)

                dWr += x_emb.T @ dr
                dUr += h_prev.T @ dr
                dbr += dr.sum(axis=0)

                dWh += x_emb.T @ dh_tilde
                dUh += (r * h_prev).T @ dh_tilde
                dbh += dh_tilde.sum(axis=0)

                dE[bx[:, step]] += dz @ Wz.T + dr @ Wr.T + dh_tilde @ Wh.T

                dh_next = dh_prev

            grads = [dE, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWo, dbo]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    magic = 0x4D494E52  # "MINR"
    hdr = struct.pack("<6i", magic, d, EMB_DIM, HIDDEN, C, 0)  # last 0 reserved
    blob = hdr
    for p in params:
        blob += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 24 || hd[0] != 0x4D494E52) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], EMB = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || EMB != 32 || H != 128) { fprintf(stderr, "unexpected dims\n"); return 3; }

    float *p = (float *)(hd + 6);
    float *E  = p; p += 256 * EMB;
    float *Wz = p; p += EMB * H;
    float *Uz = p; p += H * H;
    float *bz = p; p += H;
    float *Wr = p; p += EMB * H;
    float *Ur = p; p += H * H;
    float *br = p; p += H;
    float *Wh = p; p += EMB * H;
    float *Uh = p; p += H * H;
    float *bh = p; p += H;
    float *Wo = p; p += H * C;
    float *bo = p; p += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(H * sizeof(float));
    float *xemb = malloc(EMB * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = E + xi[step] * EMB;
            memcpy(xemb, e, EMB * sizeof(float));

            // z = sigmoid(xemb @ Wz + h @ Uz + bz)
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < EMB; k2++) sum += xemb[k2] * Wz[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Uz[k2 * H + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(xemb @ Wr + h @ Ur + br)
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < EMB; k2++) sum += xemb[k2] * Wr[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Ur[k2 * H + j];
                r[j] = sigmoid(sum);
            }
            // h_tilde = tanh(xemb @ Wh + (r * h) @ Uh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < EMB; k2++) sum += xemb[k2] * Wh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * Uh[k2 * H + j];
                h_tilde[j] = tanh_f(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < H; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
        }

        // logits = h @ Wo + bo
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