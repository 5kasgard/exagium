```hypothesis
A small GRU (64 hidden units) processes the 16-byte context sequentially, learning position-invariant transitions and long-range dependencies that fixed-window linear models and n-grams miss. Training with Adam on the full 24k sequences should surpass Kneser-Ney's 0.5157 dev accuracy. If dev accuracy stays ≤0.5157, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

H = 64
SEED, LR, BATCH, EPOCHS = 1, 1e-3, 64, 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def dsigmoid(y): return y * (1.0 - y)
def dtanh(y): return 1.0 - y * y

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]; d = X.shape[1]; n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters (float32)
    E = (rng.normal(0, 0.01, (256, H))).astype(np.float32)
    Wz = (rng.normal(0, 0.01, (H, H))).astype(np.float32); Uz = (rng.normal(0, 0.01, (H, H))).astype(np.float32); bz = np.zeros(H, np.float32)
    Wr = (rng.normal(0, 0.01, (H, H))).astype(np.float32); Ur = (rng.normal(0, 0.01, (H, H))).astype(np.float32); br = np.zeros(H, np.float32)
    Wn = (rng.normal(0, 0.01, (H, H))).astype(np.float32); Un = (rng.normal(0, 0.01, (H, H))).astype(np.float32); bn = np.zeros(H, np.float32)
    Wo = (rng.normal(0, 0.01, (H, C))).astype(np.float32); bo = np.zeros(C, np.float32)

    params = [E, Wz, Uz, bz, Wr, Ur, br, Wn, Un, bn, Wo, bo]
    m = [np.zeros_like(p, np.float32) for p in params]
    v = [np.zeros_like(p, np.float32) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]; yb = y[idx]
            bsz = len(yb)

            # forward
            h = np.zeros((bsz, H), np.float32)
            hs = [h.copy()]
            zs, rs, ns = [], [], []
            for step in range(d):
                x_emb = E[xb[:, step]]          # (bsz, H)
                z = sigmoid(x_emb @ Wz.T + h @ Uz.T + bz)
                r = sigmoid(x_emb @ Wr.T + h @ Ur.T + br)
                n_pre = x_emb @ Wn.T + (r * h) @ Un.T + bn
                n_act = np.tanh(n_pre)
                h = (1 - z) * n_act + z * h
                hs.append(h.copy())
                zs.append(z); rs.append(r); ns.append(n_act)
            logits = h @ Wo.T + bo
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(bsz), yb] + 1e-12).mean()

            # backward
            dlogits = probs.copy()
            dlogits[np.arange(bsz), yb] -= 1.0
            dlogits /= bsz

            dWo = hs[-1].T @ dlogits
            dbo = dlogits.sum(axis=0)
            dh = dlogits @ Wo

            dWz = dUz = dbz = np.zeros_like(Wz), np.zeros_like(Uz), np.zeros_like(bz)
            dWr = dUr = dbr = np.zeros_like(Wr), np.zeros_like(Ur), np.zeros_like(br)
            dWn = dUn = dbn = np.zeros_like(Wn), np.zeros_like(Un), np.zeros_like(bn)
            dE = np.zeros_like(E)

            for step in reversed(range(d)):
                z, r, n_act = zs[step], rs[step], ns[step]
                h_prev = hs[step]
                x_emb = E[xb[:, step]]

                dn_act = dh * (1 - z)
                dz = dh * (h_prev - n_act)
                dr = dh * 0  # will add from n_pre path
                dh_prev = dh * z

                dn_pre = dn_act * dtanh(n_act)
                dWn += x_emb.T @ dn_pre
                dUn += (r * h_prev).T @ dn_pre
                dbn += dn_pre.sum(axis=0)
                dx_emb_n = dn_pre @ Wn
                d_rh = dn_pre @ Un
                dr += d_rh * h_prev
                dh_prev += d_rh * r

                dz_pre = dz * dsigmoid(z)
                dWz += x_emb.T @ dz_pre
                dUz += h_prev.T @ dz_pre
                dbz += dz_pre.sum(axis=0)
                dx_emb_z = dz_pre @ Wz
                dh_prev += dz_pre @ Uz

                dr_pre = dr * dsigmoid(r)
                dWr += x_emb.T @ dr_pre
                dUr += h_prev.T @ dr_pre
                dbr += dr_pre.sum(axis=0)
                dx_emb_r = dr_pre @ Wr
                dh_prev += dr_pre @ Ur

                dx_emb = dx_emb_n + dx_emb_z + dx_emb_r
                np.add.at(dE, xb[:, step], dx_emb)

                dh = dh_prev

            grads = [dE, dWz, dUz, dbz, dWr, dUr, dbr, dWn, dUn, dbn, dWo, dbo]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, H, C, then all arrays in order
    magic = 0x47525531  # "GRU1"
    out = struct.pack("<4i", magic, d, H, C)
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanhf(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *E = p; p += 256 * H;
    const float *Wz = p; p += H * H;
    const float *Uz = p; p += H * H;
    const float *bz = p; p += H;
    const float *Wr = p; p += H * H;
    const float *Ur = p; p += H * H;
    const float *br = p; p += H;
    const float *Wn = p; p += H * H;
    const float *Un = p; p += H * H;
    const float *bn = p; p += H;
    const float *Wo = p; p += H * C;
    const float *bo = p; p += C;
    long expected = 16 + 4L * (256*H + 3*(H*H+H) + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(H * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *n_pre = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = E + xi[step] * H;
            memcpy(x_emb, e, H * sizeof(float));
            for (int j = 0; j < H; j++) {
                float sum_z = bz[j], sum_r = br[j], sum_n = bn[j];
                for (int k = 0; k < H; k++) {
                    sum_z += x_emb[k] * Wz[j*H + k] + h[k] * Uz[j*H + k];
                    sum_r += x_emb[k] * Wr[j*H + k] + h[k] * Ur[j*H + k];
                    sum_n += x_emb[k] * Wn[j*H + k] + h[k] * r[k] * Un[j*H + k];
                }
                z[j] = sigmoidf(sum_z);
                r[j] = sigmoidf(sum_r);
                n_pre[j] = tanhf(sum_n);
            }
            for (int j = 0; j < H; j++) {
                h[j] = (1.0f - z[j]) * n_pre[j] + z[j] * h[j];
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wo[j*C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```