```hypothesis
Family: label-gru (GRU with embeddings). A small gated recurrent unit processes the 16-byte sequence step by step, capturing sequential dependencies that n-gram smoothers approximate with fixed context. With 32-d embeddings and 64 hidden units it has ~25k parameters, trainable in minutes. If dev accuracy does not exceed 0.5157, the task is too data-limited for neural sequential models to beat heavily smoothed n-grams.
```

```python
"""label-gru: GRU with embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# hyper-parameters
EMB_DIM = 32
HIDDEN = 64
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
CLIP = 1.0

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def gru_forward(x, h, params):
    # x: (B, E), h: (B, H), params: dict
    Wxz, Whz, bz = params['Wxz'], params['Whz'], params['bz']
    Wxr, Whr, br = params['Wxr'], params['Whr'], params['br']
    Wxn, Whn, bn = params['Wxn'], params['Whn'], params['bn']
    z = sigmoid(x @ Wxz + h @ Whz + bz)
    r = sigmoid(x @ Wxr + h @ Whr + br)
    n = np.tanh(x @ Wxn + (r * h) @ Whn + bn)
    h_new = (1 - z) * n + z * h
    return h_new, (z, r, n, h)

def gru_backward(dh_next, cache, x, params):
    z, r, n, h_prev = cache
    # gradients for h_new
    dz = (dh_next * (h_prev - n)) * z * (1 - z)
    dr = (dh_next * (z - 1) * (1 - n**2) * h_prev @ params['Whn'].T) * r * (1 - r)
    dn = (dh_next * (1 - z)) * (1 - n**2)
    dh_prev = dh_next * z + dr @ params['Whr'].T + dz @ params['Whz'].T + dn @ params['Whn'].T
    # parameter gradients
    dWxz = x.T @ dz; dWhz = h_prev.T @ dz; dbz = dz.sum(0)
    dWxr = x.T @ dr; dWhr = h_prev.T @ dr; dbr = dr.sum(0)
    dWxn = x.T @ dn; dWhn = (r * h_prev).T @ dn; dbn = dn.sum(0)
    dx = dz @ params['Wxz'].T + dr @ params['Wxr'].T + dn @ params['Wxn'].T
    grads = {'Wxz': dWxz, 'Whz': dWhz, 'bz': dbz,
             'Wxr': dWxr, 'Whr': dWhr, 'br': dbr,
             'Wxn': dWxn, 'Whn': dWhn, 'bn': dbn}
    return dx, dh_prev, grads

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]

    # parameters
    params = {}
    scale = 0.1
    params['emb'] = rng.uniform(-scale, scale, (C, EMB_DIM)).astype(np.float32)
    for name in ['Wxz','Whz','bz','Wxr','Whr','br','Wxn','Whn','bn']:
        if name.endswith('b'):
            params[name] = np.zeros(HIDDEN, np.float32)
        else:
            fan_in = EMB_DIM if name[1]=='x' else HIDDEN
            params[name] = rng.uniform(-scale, scale, (fan_in, HIDDEN)).astype(np.float32)
    params['Wout'] = rng.uniform(-scale, scale, (HIDDEN, C)).astype(np.float32)
    params['bout'] = np.zeros(C, np.float32)

    # Adam state
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            emb_seq = params['emb'][xb]          # (B, 16, E)
            h = np.zeros((B, HIDDEN), np.float32)
            caches = []
            for step in range(d):
                x_step = emb_seq[:, step, :]
                h, cache = gru_forward(x_step, h, params)
                caches.append(cache)
            logits = h @ params['Wout'] + params['bout']   # (B, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # backward
            dWout = h.T @ probs
            dbout = probs.sum(0)
            dh = probs @ params['Wout'].T
            grads = {k: np.zeros_like(v) for k, v in params.items()}
            grads['Wout'] = dWout; grads['bout'] = dbout
            for step in reversed(range(d)):
                cache = caches[step]
                x_step = emb_seq[:, step, :]
                dx, dh, g = gru_backward(dh, cache, x_step, params)
                for k in g:
                    grads[k] += g[k]
                # embedding gradients
                grads['emb'][xb[:, step]] += dx

            # L2
            for k in params:
                if not k.endswith('b'):
                    grads[k] += L2 * params[k]

            # Adam update
            t += 1
            for k in params:
                m, v = state[k]
                g = grads[k]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                params[k] -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[k] = (m, v)

    # write weights
    # magic 0x47525531 ('GRU1'), d, E, H, C
    header = struct.pack("<5i", 0x47525531, d, EMB_DIM, HIDDEN, C)
    out = bytearray(header)
    out += params['emb'].astype("<f4").tobytes()
    for name in ['Wxz','Whz','bz','Wxr','Whr','br','Wxn','Whn','bn']:
        out += params[name].astype("<f4").tobytes()
    out += params['Wout'].astype("<f4").tobytes()
    out += params['bout'].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (each 0..64). Output record: 1 byte class index. */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header dims\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *emb = ptr; ptr += 65 * E;
    const float *Wxz = ptr; ptr += E * H;
    const float *Whz = ptr; ptr += H * H;
    const float *bz  = ptr; ptr += H;
    const float *Wxr = ptr; ptr += E * H;
    const float *Whr = ptr; ptr += H * H;
    const float *br  = ptr; ptr += H;
    const float *Wxn = ptr; ptr += E * H;
    const float *Whn = ptr; ptr += H * H;
    const float *bn  = ptr; ptr += H;
    const float *Wout = ptr; ptr += H * C;
    const float *bout = ptr; ptr += C;

    size_t expected = 20 + 4 * (65*E + 3*(E*H + H*H + H) + H*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *gate = malloc(3 * H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            int idx = xi[step];
            const float *e = emb + idx * E;
            memcpy(x_emb, e, E * sizeof(float));

            /* z = sigmoid(x*Wxz + h*Whz + bz) */
            for (int j = 0; j < H; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * Wxz[k2*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Whz[k2*H + j];
                gate[j] = sigmoid(sum);
            }
            /* r = sigmoid(x*Wxr + h*Whr + br) */
            for (int j = 0; j < H; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * Wxr[k2*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Whr[k2*H + j];
                gate[H + j] = sigmoid(sum);
            }
            /* n = tanh(x*Wxn + (r*h)*Whn + bn) */
            for (int j = 0; j < H; j++) {
                float sum = bn[j];
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * Wxn[k2*H + j];
                for (int k2 = 0; k2 < H; k2++) sum += gate[H + k2] * h[k2] * Whn[k2*H + j];
                gate[2*H + j] = tanh_f(sum);
            }
            /* h_new = (1-z)*n + z*h */
            for (int j = 0; j < H; j++) {
                float z = gate[j];
                h_new[j] = (1.0f - z) * gate[2*H + j] + z * h[j];
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        /* output logits */
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[j*C + c];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```