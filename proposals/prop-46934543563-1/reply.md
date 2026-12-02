```hypothesis
A small GRU with shared character embeddings captures sequential dependencies better than n-gram smoothing.
With 32-dim embeddings and 64 hidden units, the model has ~31k parameters and should exceed Kneser-Ney's 0.5157 accuracy
while keeping inference under 10k instructions/item. If dev accuracy stays below 0.50, the recurrent structure
or training dynamics are insufficient for this task.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
E, H, C = 32, 64, 65
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-5, 64, 600000, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    assert d == 16 and C == card["classes"]

    rng = np.random.default_rng(SEED)
    # params: embed(256,E), Wz,Eh,Wr,Eh,Wh,Eh, bz,br,bh, Wout,H*C, bout,C
    embed = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    def init_w(in_dim, out_dim):
        return (rng.uniform(-1, 1, (in_dim, out_dim)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
    def init_b(dim):
        return np.zeros(dim, np.float32)
    Wz = init_w(E + H, H); Wr = init_w(E + H, H); Wh = init_w(E + H, H)
    bz = init_b(H); br = init_b(H); bh = init_b(H)
    Wout = init_w(H, C); bout = init_b(C)
    params = [embed, Wz, Wr, Wh, bz, br, bh, Wout, bout]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)
            # forward
            x_emb = embed[xb]  # (B,16,E)
            h = np.zeros((B, H), np.float32)
            zs, rs, hts, hs, concats, concat_rs = [], [], [], [], [], []
            for step in range(16):
                xt = x_emb[:, step, :]
                concat = np.concatenate([xt, h], axis=1)  # (B, E+H)
                z = sigmoid(concat @ Wz + bz)
                r = sigmoid(concat @ Wr + br)
                concat_r = np.concatenate([xt, r * h], axis=1)
                ht = np.tanh(concat_r @ Wh + bh)
                h = (1 - z) * h + z * ht
                zs.append(z); rs.append(r); hts.append(ht); hs.append(h)
                concats.append(concat); concat_rs.append(concat_r)
            logits = h @ Wout + bout
            # loss & grad on logits
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            # gradients
            grads = [np.zeros_like(p) for p in params]
            # output layer
            grads[7] = hs[-1].T @ grad_logits
            grads[8] = grad_logits.sum(axis=0)
            dh = grad_logits @ Wout.T
            # BPTT
            dWz = np.zeros_like(Wz); dWr = np.zeros_like(Wr); dWh = np.zeros_like(Wh)
            dbz = np.zeros_like(bz); dbr = np.zeros_like(br); dbh = np.zeros_like(bh)
            dembed = np.zeros_like(embed)
            for step in reversed(range(16)):
                z, r, ht, h_prev = zs[step], rs[step], hts[step], (hs[step-1] if step>0 else np.zeros((B,H),np.float32))
                concat, concat_r = concats[step], concat_rs[step]
                # dh = (1-z)*dh_next + ... but we already have dh for this step
                # compute gradients for this step
                dht = dh * z
                dz = dh * (ht - h_prev)
                # ht = tanh(concat_r @ Wh + bh)
                dpre_ht = dht * (1 - ht*ht)
                dWh += concat_r.T @ dpre_ht
                dbh += dpre_ht.sum(axis=0)
                dconcat_r = dpre_ht @ Wh.T
                # concat_r = [xt, r*h_prev]
                dxt_r = dconcat_r[:, :E]
                drh = dconcat_r[:, E:]
                dr = drh * h_prev
                dh_prev_from_r = drh * r
                # r = sigmoid(concat @ Wr + br)
                dpre_r = dr * r * (1 - r)
                dWr += concat.T @ dpre_r
                dbr += dpre_r.sum(axis=0)
                dconcat_r = dpre_r @ Wr.T
                # z = sigmoid(concat @ Wz + bz)
                dpre_z = dz * z * (1 - z)
                dWz += concat.T @ dpre_z
                dbz += dpre_z.sum(axis=0)
                dconcat_z = dpre_z @ Wz.T
                # concat = [xt, h_prev]
                dxt_z = dconcat_z[:, :E]
                dh_prev_z = dconcat_z[:, E:]
                # total dxt and dh_prev
                dxt = dxt_r + dxt_z
                dh_prev = dh_prev_from_r + dh_prev_z
                # accumulate embedding grad
                dembed[xb[:, step]] += dxt
                dh = dh_prev  # for next iteration
            grads[0] = dembed
            grads[1] = dWz; grads[2] = dWr; grads[3] = dWh
            grads[4] = dbz; grads[5] = dbr; grads[6] = dbh
            # L2 on weights (not biases or embed)
            for i in [1,2,3,7]:
                grads[i] += L2 * params[i]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t); v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, E, H, C, then embed, Wz,Wr,Wh, bz,br,bh, Wout, bout
    magic = 0x47525531  # GRU1
    out = struct.pack("<5i", magic, d, E, H, C)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L*(256L*E + 3L*(E+H)*H + 3L*H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += 256 * E;
    const float *Wz = p; p += (E+H)*H;
    const float *Wr = p; p += (E+H)*H;
    const float *Wh = p; p += (E+H)*H;
    const float *bz = p; p += H;
    const float *br = p; p += H;
    const float *bh = p; p += H;
    const float *Wout = p; p += H*C;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *concat = malloc((E+H) * sizeof(float));
    float *concat_r = malloc((E+H) * sizeof(float));
    float *z = malloc(H * sizeof(float));
    float *r = malloc(H * sizeof(float));
    float *ht = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            const float *emb = embed + xi[step] * E;
            memcpy(concat, emb, E * sizeof(float));
            memcpy(concat + E, h, H * sizeof(float));
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k = 0; k < E+H; k++) sum += concat[k] * Wz[k*H + j];
                z[j] = sigmoid(sum);
            }
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k = 0; k < E+H; k++) sum += concat[k] * Wr[k*H + j];
                r[j] = sigmoid(sum);
            }
            memcpy(concat_r, emb, E * sizeof(float));
            for (int j = 0; j < H; j++) concat_r[E + j] = r[j] * h[j];
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < E+H; k++) sum += concat_r[k] * Wh[k*H + j];
                ht[j] = tanhf(sum);
            }
            for (int j = 0; j < H; j++) h[j] = (1 - z[j]) * h[j] + z[j] * ht[j];
        }
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j*C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```