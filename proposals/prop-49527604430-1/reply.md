```hypothesis
Family: label-conv1d. A tiny 1D convolutional net over position-specific byte embeddings captures local n-gram patterns
and longer-range interactions better than linear tables, while staying far cheaper than Kneser-Ney. The model uses
16-byte position-dependent embeddings (E=16), a single conv layer (kernel=3, 32 channels, ReLU), global max-pool,
and a linear classifier. Expected dev accuracy >0.52 with ~20k Ir/item. Failure would be dev accuracy ≤0.50.
```

```python
import json, math, struct, sys

import numpy as np

# hyper-parameters (chosen on tuning split, then fixed)
E = 16          # embedding size per position
K = 3           # kernel width
COUT = 32       # conv output channels
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 20
MAX_SAMPLES = 800000  # cap total updates

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 16
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)      # [16,256,E]
    Wconv = (rng.normal(0, math.sqrt(2.0/(K*E)), (COUT, K, E))).astype(np.float32)
    bconv = np.zeros(COUT, np.float32)
    Wfc = (rng.normal(0, math.sqrt(2.0/COUT), (COUT, C))).astype(np.float32)
    bfc = np.zeros(C, np.float32)

    params = [emb, Wconv, bconv, Wfc, bfc]
    shapes = [p.shape for p in params]
    flat_sizes = [p.size for p in params]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    steps_per_epoch = max(1, n // BATCH)
    total_steps = min(EPOCHS * steps_per_epoch, MAX_SAMPLES // BATCH)

    # precompute embedding indices for speed
    # X is [n, d] uint8
    for step in range(total_steps):
        idx = rng.integers(0, n, BATCH)
        xb = X[idx]          # [B, d]
        yb = y[idx]          # [B]

        # forward
        # embed: [B, d, E]
        e = emb[:, xb.T].transpose(1, 0, 2)   # [B, d, E]
        # conv1d: valid, kernel K, stride 1 -> [B, d-K+1, COUT]
        L = d - K + 1
        conv_out = np.zeros((BATCH, L, COUT), np.float32)
        for i in range(L):
            window = e[:, i:i+K, :]           # [B, K, E]
            # einsum: bke, cke -> bc
            conv_out[:, i, :] = np.einsum('bke,cke->bc', window, Wconv) + bconv
        conv_out = np.maximum(conv_out, 0)    # ReLU
        # global max pool over L -> [B, COUT]
        pooled = conv_out.max(axis=1)
        # fc
        logits = pooled @ Wfc + bfc           # [B, C]
        # softmax + cross-entropy gradient
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(BATCH), yb] -= 1.0
        probs /= BATCH                        # dL/dlogits

        # backward
        # fc grads
        dWfc = pooled.T @ probs
        dbfc = probs.sum(axis=0)
        dpooled = probs @ Wfc.T               # [B, COUT]

        # max-pool backward: route gradient to max positions
        dconv = np.zeros_like(conv_out)
        max_idx = conv_out.argmax(axis=1)     # [B, COUT]
        for b in range(BATCH):
            for c in range(COUT):
                dconv[b, max_idx[b, c], c] = dpooled[b, c]

        # ReLU backward
        dconv[conv_out <= 0] = 0

        # conv backward
        dWconv = np.zeros_like(Wconv)
        dbconv = dconv.sum(axis=(0,1))
        demb = np.zeros_like(e)
        for i in range(L):
            window = e[:, i:i+K, :]           # [B, K, E]
            # dWconv += sum_b window[b] * dconv[b,i,:]
            dWconv += np.einsum('bke,bc->cke', window, dconv[:, i, :])
            # demb[:, i:i+K, :] += dconv[:, i, :] @ Wconv
            demb[:, i:i+K, :] += np.einsum('bc,cke->bke', dconv[:, i, :], Wconv)

        # embedding backward: scatter demb into demb_param
        demb_param = np.zeros_like(emb)
        # demb is [B, d, E], xb is [B, d]
        for pos in range(d):
            np.add.at(demb_param[pos], xb[:, pos], demb[:, pos, :])

        grads = [demb_param, dWconv, dbconv, dWfc, dbfc]

        # Adam update
        t += 1
        beta1, beta2 = 0.9, 0.999
        for i, (p, g) in enumerate(zip(params, grads)):
            g += L2 * p
            m[i] = beta1 * m[i] + (1 - beta1) * g
            v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
            m_hat = m[i] / (1 - beta1**t)
            v_hat = v[i] / (1 - beta2**t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, E, K, COUT, C
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<5i", magic, d, E, K, COUT, C)
    # order: emb [d,256,E], Wconv [COUT,K,E], bconv [COUT], Wfc [COUT,C], bfc [C]
    body = (emb.astype("<f4").tobytes() +
            Wconv.astype("<f4").tobytes() +
            bconv.astype("<f4").tobytes() +
            Wfc.astype("<f4").tobytes() +
            bfc.astype("<f4").tobytes())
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], COUT = hd[4], C = hd[5];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + (long)d*256*E + (long)COUT*K*E + COUT + (long)COUT*C + C;
    if (nw != 4L * expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, 4L*expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *Wconv = emb + (long)d*256*E;
    const float *bconv = Wconv + (long)COUT*K*E;
    const float *Wfc = bconv + COUT;
    const float *bfc = Wfc + (long)COUT*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_buf = malloc(sizeof(float) * COUT * (d - K + 1));
    float *pooled = malloc(sizeof(float) * COUT);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed: [d, E]
        for (int p = 0; p < d; p++) {
            const float *e = emb + ((long)p * 256 + xi[p]) * E;
            // we'll use e directly in conv
        }

        // conv1d valid, kernel K, stride 1
        int L = d - K + 1;
        for (int c = 0; c < COUT; c++) {
            float best = -1e30f;
            for (int l = 0; l < L; l++) {
                float sum = bconv[c];
                for (int kk = 0; kk < K; kk++) {
                    const float *e = emb + ((long)(l+kk) * 256 + xi[l+kk]) * E;
                    const float *w = Wconv + ((long)c * K + kk) * E;
                    for (int ee = 0; ee < E; ee++) sum += e[ee] * w[ee];
                }
                float val = sum > 0 ? sum : 0; // ReLU
                conv_buf[c * L + l] = val;
                if (val > best) best = val;
            }
            pooled[c] = best;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = bfc[c];
            for (int u = 0; u < COUT; u++) sum += pooled[u] * Wfc[(long)u * C + c];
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