```hypothesis
Family: label-cnn16. A shallow 1D CNN over per-position byte embeddings captures local n-gram statistics with weight sharing across positions, generalizing better than fixed-order Kneser-Ney. With 32-d embeddings, 64 filters of width 3, and a linear classifier, it should exceed 0.52 dev accuracy at ~20k Ir/item. Failure: if dev accuracy < 0.45 or inference > 100k Ir/item, the design is too heavy or ineffective.
```

```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Hyperparameters
D = 32          # embedding dimension
K = 3           # kernel width
F = 64          # number of filters
C = 65          # number of classes (from card)
LR = 1e-3
L2 = 1e-4
BATCH = 256
EPOCHS = 15
SEED = 1
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = rng.normal(0, 0.01, size=(16, 256, D)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (K * D)), size=(F, K, D)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), size=(C, F)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [embed, conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = xb.shape[0]

            # Forward
            emb = embed[np.arange(16), xb.T].transpose(1, 0, 2)  # (B, 16, D)
            windows = sliding_window_view(emb, K, axis=1)        # (B, 14, K, D)
            windows_flat = windows.reshape(B * 14, K * D)

            pre_act = windows_flat @ conv_w.reshape(F, K * D).T + conv_b  # (B*14, F)
            act = np.maximum(pre_act, 0)
            act_3d = act.reshape(B, 14, F)
            pool = act_3d.max(axis=1)
            pool_argmax = act_3d.argmax(axis=1)

            logits = pool @ lin_w.T + lin_b

            # Loss and dlogits
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Backward
            dlin_w = dlogits.T @ pool + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpool = dlogits @ lin_w

            dact = np.zeros_like(act)
            for f in range(F):
                positions = pool_argmax[:, f]
                dact[np.arange(B) * 14 + positions, f] = dpool[:, f]

            dpre_act = dact * (pre_act > 0)

            dconv_w = dpre_act.T @ windows_flat + L2 * conv_w.reshape(F, K * D)
            dconv_b = dpre_act.sum(axis=0)
            dwindows_flat = dpre_act @ conv_w.reshape(F, K * D)

            dwindows = dwindows_flat.reshape(B, 14, K, D)
            demb = np.zeros_like(emb)
            for p in range(14):
                demb[:, p:p+K, :] += dwindows[:, p, :, :]

            dembed = np.zeros_like(embed)
            for j in range(16):
                for d_idx in range(D):
                    np.add.at(dembed[j, :, d_idx], xb[:, j], demb[:, j, d_idx])
            dembed += L2 * embed  # L2 on embeddings

            grads = [dembed, dconv_w.reshape(F, K, D), dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, D, K, F, C)
    out = header
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (D <= 0 || K <= 0 || F <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (16L * 256 * D + (long)F * K * D + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *conv_w = embed + 16L * 256 * D;
    const float *conv_b = conv_w + (long)F * K * D;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_buf = (float *)malloc(16 * D * sizeof(float));
    float *pool = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        for (int j = 0; j < 16; j++) {
            const float *src = embed + ((long)j * 256 + xi[j]) * D;
            float *dst = emb_buf + j * D;
            memcpy(dst, src, D * sizeof(float));
        }

        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p <= 16 - K; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + ((long)f * K + kk) * D;
                    const float *e = emb_buf + (p + kk) * D;
                    for (int d = 0; d < D; d++) {
                        sum += e[d] * w[d];
                    }
                }
                if (sum > max_val) max_val = sum;
            }
            if (max_val < 0) max_val = 0.0f;
            pool[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            const float *w = lin_w + (long)c * F;
            for (int f = 0; f < F; f++) {
                sum += pool[f] * w[f];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(emb_buf);
    free(pool);
    free(logits);
    return 0;
}
```