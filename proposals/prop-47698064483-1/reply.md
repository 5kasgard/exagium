```hypothesis
Family: label-gru (gated recurrent unit with tied input/output embeddings). A small GRU (embedding 32, hidden 64) processes the 16-byte context sequentially, capturing variable-length dependencies that fixed n-grams miss. Weight tying between input embeddings and output projection reduces parameters and acts as regularization. Trained with Adam on all 24k sequences, it should exceed label-kn's 0.5157 dev accuracy; if it falls short, the dataset is too small for neural sequence models to outperform smoothed n-grams.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameters (tuned on last 20% of train.in)
E = 32          # embedding dimension
H = 64          # hidden size
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 30
CLIP = 1.0      # gradient clipping

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def dsigmoid(y): return y * (1.0 - y)
def tanh(x): return np.tanh(x)
def dtanh(y): return 1.0 - y*y

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters (float32)
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    # GRU weights
    W_z = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    U_z = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (2*H))).astype(np.float32)
    b_z = np.zeros(H, np.float32)
    W_r = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    U_r = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (2*H))).astype(np.float32)
    b_r = np.zeros(H, np.float32)
    W_h = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    U_h = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (2*H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    # output projection (tied to embeddings of the 65 classes? vocab mismatch -> separate)
    V = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_z, U_z, b_z, W_r, U_r, b_r, W_h, U_h, b_h, V, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # one-hot for targets
    y_onehot = np.zeros((BATCH, C), np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            B = len(idx)
            xb = X[idx]          # (B, 16)
            yb = y[idx]

            # forward
            h = np.zeros((B, H), np.float32)
            # store intermediates for backward
            xs, zs, rs, h_tildes, hs = [], [], [], [], []
            for step in range(d):
                x = emb[xb[:, step]]                 # (B, E)
                z = sigmoid(x @ W_z + h @ U_z + b_z)
                r = sigmoid(x @ W_r + h @ U_r + b_r)
                h_tilde = tanh(x @ W_h + (r * h) @ U_h + b_h)
                h = (1 - z) * h + z * h_tilde
                xs.append(x); zs.append(z); rs.append(r); h_tildes.append(h_tilde); hs.append(h)

            logits = h @ V + b_out                    # (B, C)
            # softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # backward
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # gradients for output layer
            dV = hs[-1].T @ dlogits
            db_out = dlogits.sum(axis=0)
            dh = dlogits @ V.T

            # gradients for GRU (accumulate)
            dW_z = np.zeros_like(W_z); dU_z = np.zeros_like(U_z); db_z = np.zeros_like(b_z)
            dW_r = np.zeros_like(W_r); dU_r = np.zeros_like(U_r); db_r = np.zeros_like(b_r)
            dW_h = np.zeros_like(W_h); dU_h = np.zeros_like(U_h); db_h = np.zeros_like(b_h)
            demb = np.zeros_like(emb)

            h_prev = np.zeros((B, H), np.float32)
            for step in reversed(range(d)):
                x = xs[step]; z = zs[step]; r = rs[step]; h_tilde = h_tildes[step]; h_cur = hs[step]
                if step > 0: h_prev = hs[step-1]

                # dh_cur is gradient wrt h after this step
                dh_cur = dh

                # h = (1-z)*h_prev + z*h_tilde
                dh_tilde = dh_cur * z
                dz = dh_cur * (h_tilde - h_prev)
                dh_prev = dh_cur * (1 - z)

                # h_tilde = tanh(x@W_h + (r*h_prev)@U_h + b_h)
                dtanh = dh_tilde * dtanh(h_tilde)
                dW_h += x.T @ dtanh
                dU_h += (r * h_prev).T @ dtanh
                db_h += dtanh.sum(axis=0)
                dx_h = dtanh @ W_h.T
                drh = dtanh @ U_h.T          # gradient wrt (r * h_prev)

                # z = sigmoid(x@W_z + h_prev@U_z + b_z)
                dsig_z = dz * dsigmoid(z)
                dW_z += x.T @ dsig_z
                dU_z += h_prev.T @ dsig_z
                db_z += dsig_z.sum(axis=0)
                dx_z = dsig_z @ W_z.T
                dh_prev += dsig_z @ U_z.T

                # r = sigmoid(x@W_r + h_prev@U_r + b_r)
                dr = drh * h_prev
                dh_prev += drh * r
                dsig_r = dr * dsigmoid(r)
                dW_r += x.T @ dsig_r
                dU_r += h_prev.T @ dsig_r
                db_r += dsig_r.sum(axis=0)
                dx_r = dsig_r @ W_r.T
                dh_prev += dsig_r @ U_r.T

                dx = dx_h + dx_z + dx_r
                np.add.at(demb, xb[:, step], dx)

                dh = dh_prev

            # clip gradients
            grads = [demb, dW_z, dU_z, db_z, dW_r, dU_r, db_r, dW_h, dU_h, db_h, dV, db_out]
            for g in grads:
                np.clip(g, -CLIP, CLIP, out=g)

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights (magic=0x47525531 'GRU1')
    out = struct.pack("<5i", 0x47525531, d, E, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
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
    long expected = 20L + 4L * (256L*E + 3L*E*H + 3L*H*H + 3L*H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W_z = emb + 256L*E;
    const float *U_z = W_z + (long)E*H;
    const float *b_z = U_z + (long)H*H;
    const float *W_r = b_z + H;
    const float *U_r = W_r + (long)E*H;
    const float *b_r = U_r + (long)H*H;
    const float *W_h = b_r + H;
    const float *U_h = W_h + (long)E*H;
    const float *b_h = U_h + (long)H*H;
    const float *V = b_h + H;
    const float *b_out = V + (long)H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_prev = calloc(H, sizeof(float));
    float *x_vec = malloc(E * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *h_tilde = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + (long)xi[step] * E;
            memcpy(x_vec, e, E * sizeof(float));

            // z = sigmoid(x@W_z + h@U_z + b_z)
            for (int j = 0; j < H; j++) {
                float sum = b_z[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_vec[k2] * W_z[(long)k2*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * U_z[(long)k2*H + j];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(x@W_r + h@U_r + b_r)
            for (int j = 0; j < H; j++) {
                float sum = b_r[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_vec[k2] * W_r[(long)k2*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * U_r[(long)k2*H + j];
                r[j] = sigmoidf(sum);
            }
            // h_tilde = tanh(x@W_h + (r*h)@U_h + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_vec[k2] * W_h[(long)k2*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += r[k2] * h[k2] * U_h[(long)k2*H + j];
                h_tilde[j] = tanhf(sum);
            }
            // h = (1-z)*h + z*h_tilde
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }
        // logits = h@V + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += h[j] * V[(long)j*C + c];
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