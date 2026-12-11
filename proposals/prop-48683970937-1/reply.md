```hypothesis
Propose label-rnn: a fixed-context recurrent network with a shared 256×H input table, a single tanh hidden layer (H=128), and a linear output. The table merges embedding and input weights, so inference is 16 steps of table lookup + H×H matrix-vector multiply. This captures sequential dependencies that n-grams miss while staying fast. If dev accuracy ≤ 0.5157 (label‑kn) the family fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
H = 128
LR, BETA1, BETA2, EPS = 1e-3, 0.9, 0.999, 1e-8
L2 = 1e-5
BATCH = 64
EPOCHS = 30
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    C = card["classes"]
    T = card["input"]["bytes"]          # 16
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, T)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)
    # input table: 256 x H
    table = (rng.normal(0, 0.01, (256, H))).astype(np.float32)
    # recurrent weight H x H
    Whh = (rng.normal(0, 1.0/math.sqrt(H), (H, H))).astype(np.float32)
    bh = np.zeros(H, np.float32)
    # output weight C x H
    Why = (rng.normal(0, 0.01, (C, H))).astype(np.float32)
    by = np.zeros(C, np.float32)

    params = [table, Whh, bh, Why, by]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, T)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            h = np.zeros((B, H), np.float32)
            hs = np.zeros((B, T, H), np.float32)  # store for backprop
            for step in range(T):
                xv = table[xb[:, step]]           # (B, H)
                h = np.tanh(xv + h @ Whh.T + bh)
                hs[:, step] = h
            logits = h @ Why.T + by                # (B, C)
            # softmax + cross entropy
            maxl = logits.max(axis=1, keepdims=True)
            expl = np.exp(logits - maxl)
            probs = expl / expl.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
            # gradient
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # output grads
            dWhy = dlogits.T @ h + L2 * Why
            dby = dlogits.sum(axis=0)
            dh_next = dlogits @ Why                # (B, H)

            # backprop through time
            dtable = np.zeros_like(table)
            dWhh = np.zeros_like(Whh)
            dbh = np.zeros_like(bh)
            for step in reversed(range(T)):
                h_t = hs[:, step]
                dh = dh_next * (1.0 - h_t * h_t)   # tanh derivative
                dbh += dh.sum(axis=0)
                dWhh += dh.T @ hs[:, step-1] if step > 0 else dh.T @ np.zeros((B, H))
                xv = table[xb[:, step]]
                dtable[np.arange(256)[:, None], :] = 0  # we'll accumulate via indexing
                # efficient accumulation for dtable
                for b in range(B):
                    dtable[xb[b, step]] += dh[b]
                if step > 0:
                    dh_next = dh @ Whh
                else:
                    dh_next = 0

            dWhh += L2 * Whh
            grads = [dtable, dWhh, dbh, dWhy, dby]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1**t)
                v_hat = v[i] / (1 - BETA2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # write weights.bin
    # magic "RNNG" = 0x474E4E52 little-endian
    magic = 0x474E4E52
    ver = 1
    header = struct.pack("<IIIi", magic, ver, H, C)
    body = (table.astype("<f4").tobytes() +
            Whh.astype("<f4").tobytes() +
            bh.astype("<f4").tobytes() +
            Why.astype("<f4").tobytes() +
            by.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x474E4E52) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t ver = hd[1];
    if (ver != 1) { fprintf(stderr, "bad version\n"); return 3; }
    int H = hd[2], C = hd[3];
    if (H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    float *p = (float*)(hd + 4);
    float *table = p; p += 256 * H;
    float *Whh = p; p += H * H;
    float *bh = p; p += H;
    float *Why = p; p += C * H;
    float *by = p; p += C;
    if ((unsigned char*)p - wb != nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            const float *row = table + xi[step] * H;
            for (int j = 0; j < H; j++) {
                float sum = row[j] + bh[j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Whh[j * H + k2];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Why[c * H + j];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(h_new); free(logits);
    return 0;
}
```