```hypothesis
A tiny GRU with shared input embeddings (D=16, H=64) processes the 16-byte context sequentially.
It should capture variable-length dependencies better than fixed n-grams and beat Kneser-Ney (0.5157) because
the recurrent state compresses relevant history. If dev accuracy stays ≤0.51, the model is too small or
the optimization is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

# hyper-parameters
D, H, C = 16, 64, 65
SEED, LR, L2, BATCH, EPOCHS = 123, 1e-3, 1e-4, 64, 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x): return 1/(1+np.exp(-x))
def dsigmoid(y): return y*(1-y)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 16 and card["classes"] == 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Xavier init
    E  = rng.normal(0, math.sqrt(1/256), (256, D)).astype(np.float32)
    Wz = rng.normal(0, math.sqrt(1/D),   (D, H)).astype(np.float32)
    Uz = rng.normal(0, math.sqrt(1/H),   (H, H)).astype(np.float32)
    bz = np.zeros(H, np.float32)
    Wr = rng.normal(0, math.sqrt(1/D),   (D, H)).astype(np.float32)
    Ur = rng.normal(0, math.sqrt(1/H),   (H, H)).astype(np.float32)
    br = np.zeros(H, np.float32)
    Wh = rng.normal(0, math.sqrt(1/D),   (D, H)).astype(np.float32)
    Uh = rng.normal(0, math.sqrt(1/H),   (H, H)).astype(np.float32)
    bh = np.zeros(H, np.float32)
    V  = rng.normal(0, math.sqrt(1/H),   (H, C)).astype(np.float32)
    bo = np.zeros(C, np.float32)

    params = [E, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, V, bo]
    shapes = [p.shape for p in params]
    m = [np.zeros(s, np.float32) for s in shapes]
    v = [np.zeros(s, np.float32) for s in shapes]
    t = 0

    def pack_grads(g_list):
        return np.concatenate([g.ravel() for g in g_list])

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B,16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            h = np.zeros((B, H), np.float32)
            xs, hs, zs, rs, hts = [], [], [], [], []
            for step in range(16):
                x_emb = E[xb[:, step]]                # (B,D)
                z = sigmoid(x_emb @ Wz + h @ Uz + bz)
                r = sigmoid(x_emb @ Wr + h @ Ur + br)
                ht = np.tanh(x_emb @ Wh + (r * h) @ Uh + bh)
                h = (1 - z) * h + z * ht
                xs.append(x_emb); hs.append(h.copy()); zs.append(z); rs.append(r); hts.append(ht)

            logits = h @ V + bo                        # (B,C)
            # softmax + cross-entropy
            logits -= logits.max(1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # backward
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dV = hs[-1].T @ dlogits
            dbo = dlogits.sum(0)
            dh = dlogits @ V.T                          # (B,H)

            dE = np.zeros_like(E)
            dWz = np.zeros_like(Wz); dUz = np.zeros_like(Uz); dbz = np.zeros_like(bz)
            dWr = np.zeros_like(Wr); dUr = np.zeros_like(Ur); dbr = np.zeros_like(br)
            dWh = np.zeros_like(Wh); dUh = np.zeros_like(Uh); dbh = np.zeros_like(bh)

            for step in reversed(range(16)):
                x_emb = xs[step]
                h_prev = hs[step-1] if step>0 else np.zeros((B,H), np.float32)
                z = zs[step]; r = rs[step]; ht = hts[step]; h_cur = hs[step]

                # gradients from h = (1-z)*h_prev + z*ht
                dz = dh * (ht - h_prev)
                dht = dh * z
                dh_prev = dh * (1 - z)

                # ht = tanh(x_emb@Wh + (r*h_prev)@Uh + bh)
                dtanh = dht * (1 - ht*ht)
                dWh += x_emb.T @ dtanh
                dUh += (r * h_prev).T @ dtanh
                dbh += dtanh.sum(0)
                dx_emb_h = dtanh @ Wh.T
                drh = dtanh @ Uh.T                      # gradient w.r.t (r * h_prev)

                # r = sigmoid(x_emb@Wr + h_prev@Ur + br)
                dr = drh * h_prev
                dsig_r = dr * r * (1 - r)
                dWr += x_emb.T @ dsig_r
                dUr += h_prev.T @ dsig_r
                dbr += dsig_r.sum(0)
                dx_emb_r = dsig_r @ Wr.T
                dh_prev += dsig_r @ Ur.T + drh * r      # add contribution from r*h_prev via h_prev

                # z = sigmoid(x_emb@Wz + h_prev@Uz + bz)
                dsig_z = dz * z * (1 - z)
                dWz += x_emb.T @ dsig_z
                dUz += h_prev.T @ dsig_z
                dbz += dsig_z.sum(0)
                dx_emb_z = dsig_z @ Wz.T
                dh_prev += dsig_z @ Uz.T

                dx_emb = dx_emb_h + dx_emb_r + dx_emb_z
                np.add.at(dE, xb[:, step], dx_emb)

                dh = dh_prev

            # L2
            for p, dp in zip(params, [dE, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dV, dbo]):
                if p.ndim > 1: dp += L2 * p

            grads = [dE, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dV, dbo]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9*m[i] + 0.1*g
                v[i] = 0.999*v[i] + 0.001*g*g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x47525531  # 'GRU1'
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5i", magic, D, H, C, 16))
        for p in params:
            f.write(p.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static float *slurp_floats(const char *path, long *nbytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(n ? n : 1);
    if (fread(buf, 1, n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    *nbytes = n;
    return (float*)buf;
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw; float *w = slurp_floats(argv[1], &nw);
    int32_t *hd = (int32_t*)w;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3], L = hd[4];
    if (D!=16 || H!=64 || C!=65 || L!=16) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20 +
        256*D +                     // E
        D*H + H*H + H +             // Wz, Uz, bz
        D*H + H*H + H +             // Wr, Ur, br
        D*H + H*H + H +             // Wh, Uh, bh
        H*C + C;                    // V, bo
    if (nw != (long)expected*4) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected*4); return 3; }

    float *p = w + 5;  // skip header
    float *E  = p; p += 256*D;
    float *Wz = p; p += D*H;
    float *Uz = p; p += H*H;
    float *bz = p; p += H;
    float *Wr = p; p += D*H;
    float *Ur = p; p += H*H;
    float *br = p; p += H;
    float *Wh = p; p += D*H;
    float *Uh = p; p += H*H;
    float *bh = p; p += H;
    float *V  = p; p += H*C;
    float *bo = p; p += C;

    long nx = 0; unsigned char *x = NULL;
    long N = atol(argv[3]);
    if (N) x = (unsigned char*)slurp_floats(argv[2], &nx);  // reuse slurp for bytes
    long pos = 0;

    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(D * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *ht = malloc(H * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, H*sizeof(float));
        for (int step = 0; step < 16; step++) {
            // embedding lookup
            const float *e = E + xi[step] * D;
            memcpy(x_emb, e, D*sizeof(float));

            // z = sigmoid(x_emb*Wz + h*Uz + bz)
            for (int j=0;j<H;j++) { z[j]=bz[j]; }
            for (int d=0; d<D; d++) {
                float xd = x_emb[d];
                const float *wz = Wz + d*H;
                for (int j=0;j<H;j++) z[j] += xd * wz[j];
            }
            for (int u=0; u<H; u++) {
                float hu = h[u];
                const float *uz = Uz + u*H;
                for (int j=0;j<H;j++) z[j] += hu * uz[j];
            }
            for (int j=0;j<H;j++) z[j] = sigmoid(z[j]);

            // r = sigmoid(x_emb*Wr + h*Ur + br)
            for (int j=0;j<H;j++) { r[j]=br[j]; }
            for (int d=0; d<D; d++) {
                float xd = x_emb[d];
                const float *wr = Wr + d*H;
                for (int j=0;j<H;j++) r[j] += xd * wr[j];
            }
            for (int u=0; u<H; u++) {
                float hu = h[u];
                const float *ur = Ur + u*H;
                for (int j=0;j<H;j++) r[j] += hu * ur[j];
            }
            for (int j=0;j<H;j++) r[j] = sigmoid(r[j]);

            // ht = tanh(x_emb*Wh + (r*h)*Uh + bh)
            for (int j=0;j<H;j++) { ht[j]=bh[j]; }
            for (int d=0; d<D; d++) {
                float xd = x_emb[d];
                const float *wh = Wh + d*H;
                for (int j=0;j<H;j++) ht[j] += xd * wh[j];
            }
            for (int u=0; u<H; u++) {
                float rhu = r[u] * h[u];
                const float *uh = Uh + u*H;
                for (int j=0;j<H;j++) ht[j] += rhu * uh[j];
            }
            for (int j=0;j<H;j++) ht[j] = tanh_f(ht[j]);

            // h = (1-z)*h + z*ht
            for (int j=0;j<H;j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * ht[j];
        }

        // output layer
        for (int c=0;c<C;c++) scores[c] = bo[c];
        for (int u=0; u<H; u++) {
            float hu = h[u];
            const float *v = V + u*C;
            for (int c=0; c<C; c++) scores[c] += hu * v[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c=1; c<C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```