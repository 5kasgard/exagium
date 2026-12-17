```hypothesis
Family: label-conv1d-pos (1D CNN with positional embeddings). The anomaly task involves 64-sample time-series windows where 10% contain a local anomaly (spike, level shift, frequency change). A linear model (label-linear) uses per-position embeddings but cannot capture local interactions between adjacent samples. A small 1D convolution on top of learned token+positional embeddings can detect local anomaly patterns while retaining position-specific sinusoid phase information. Expected to beat label-linear on dev accuracy with similar or lower per-item cost (few hundred KB weights, ~25k multiply-adds per item). If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis is falsified.
```

```python
"""label-conv1d-pos: 1D CNN with token+positional embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: token_emb[256,D] + pos_emb[64,D] -> 1D conv(K filters, kernel L, padding same) -> ReLU -> global max pool -> Linear(2).
Hyperparameters: D=8, K=16, L=3, LR=3e-3, L2=1e-4, BATCH=64, MAX_EPOCHS=100, SAMPLES=600000.
Weight format: magic 0x434E5631, int32 d,D,K,L,C; float32 token_emb[256*D], pos_emb[d*D], conv_w[K*L*D], conv_b[K], fc_w[K*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

D, K, L = 8, 16, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = L // 2
MAGIC = 0x434E5631  # 'CNV1'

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

    rng = np.random.default_rng(SEED)
    # init
    token_emb = rng.normal(0, 0.01, (256, D)).astype(np.float32)
    pos_emb = rng.normal(0, 0.01, (d, D)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (L * D)), (K, L, D)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / K), (K, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [token_emb, pos_emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(batch_idx):
        x = X[batch_idx]  # (B, d)
        B = x.shape[0]
        # embed: (B, d, D)
        emb = token_emb[x] + pos_emb[None, :, :]
        # conv: (B, d, K)
        conv_out = np.zeros((B, d, K), np.float32)
        for k in range(K):
            for l in range(L):
                idx = np.arange(d) + l - PAD
                mask = (idx >= 0) & (idx < d)
                valid_idx = idx[mask]
                if valid_idx.size:
                    conv_out[:, mask, k] += emb[:, valid_idx, :] @ conv_w[k, l, :].T
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # global max pool: (B, K)
        pooled = conv_out.max(axis=1)
        # linear: (B, C)
        logits = pooled @ fc_w + fc_b
        return logits, emb, conv_out, pooled

    def loss_grad(logits, yy):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yy] -= 1.0
        return probs / B  # dL/dlogits

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            yy = y[idx]
            logits, emb, conv_out, pooled = forward(idx)
            g_logits = loss_grad(logits, yy)  # (B, C)

            # grad fc
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            # grad pooled
            g_pooled = g_logits @ fc_w.T  # (B, K)
            # grad conv_out (after ReLU)
            g_conv_out = np.zeros_like(conv_out)
            for b in range(len(idx)):
                for k in range(K):
                    max_pos = np.argmax(conv_out[b, :, k])
                    g_conv_out[b, max_pos, k] = g_pooled[b, k]
            # grad conv_w, conv_b
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                g_conv_b[k] = g_conv_out[:, :, k].sum()
                for l in range(L):
                    idx_t = np.arange(d) + l - PAD
                    mask = (idx_t >= 0) & (idx_t < d)
                    valid_t = idx_t[mask]
                    if valid_t.size:
                        g_conv_w[k, l] = g_conv_out[:, mask, k].T @ emb[:, valid_t, :]
            # grad emb
            g_emb = np.zeros_like(emb)
            for k in range(K):
                for l in range(L):
                    idx_t = np.arange(d) + l - PAD
                    mask = (idx_t >= 0) & (idx_t < d)
                    valid_t = idx_t[mask]
                    if valid_t.size:
                        g_emb[:, valid_t, :] += g_conv_out[:, mask, k][:, :, None] * conv_w[k, l, :]
            # grad token_emb and pos_emb
            g_token_emb = np.zeros_like(token_emb)
            g_pos_emb = np.zeros_like(pos_emb)
            xb = X[idx]
            for b in range(len(idx)):
                for j in range(d):
                    g_token_emb[xb[b, j]] += g_emb[b, j]
                    g_pos_emb[j] += g_emb[b, j]
            g_token_emb += L2 * token_emb
            g_pos_emb += L2 * pos_emb

            grads = [g_token_emb, g_pos_emb, g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, D, K, L, C)
    out += token_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d-pos inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], L = hd[4], C = hd[5];
    if (d != 64 || C != 2 || D <= 0 || K <= 0 || L <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    int PAD = L / 2;
    long expected = 20L + (long)256 * D + (long)d * D + (long)K * L * D + K + (long)K * C + C;
    expected *= 4;  // float32 bytes
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *token_emb = p; p += 256 * D;
    const float *pos_emb = p; p += d * D;
    const float *conv_w = p; p += (long)K * L * D;
    const float *conv_b = p; p += K;
    const float *fc_w = p; p += (long)K * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc((long)d * D * sizeof(float));
    float *conv_out = malloc((long)d * K * sizeof(float));
    float *pooled = malloc((long)K * sizeof(float));
    float *logits = malloc((long)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed: emb[j*D + c] = token_emb[xi[j]*D + c] + pos_emb[j*D + c]
        for (int j = 0; j < d; j++) {
            const float *te = token_emb + xi[j] * D;
            const float *pe = pos_emb + j * D;
            float *e = emb + j * D;
            for (int c = 0; c < D; c++) e[c] = te[c] + pe[c];
        }

        // conv + ReLU
        for (int kk = 0; kk < K; kk++) {
            const float *bias = conv_b + kk;
            float *out_k = conv_out + kk;
            for (int j = 0; j < d; j++) out_k[j * K] = bias[0];  // init with bias
            for (int l = 0; l < L; l++) {
                const float *w = conv_w + ((long)kk * L + l) * D;
                for (int j = 0; j < d; j++) {
                    int src = j + l - PAD;
                    if (src >= 0 && src < d) {
                        const float *e = emb + src * D;
                        float *out = conv_out + j * K + kk;
                        for (int c = 0; c < D; c++) out[0] += e[c] * w[c];
                    }
                }
            }
            // ReLU
            for (int j = 0; j < d; j++) {
                float *out = conv_out + j * K + kk;
                if (out[0] < 0.0f) out[0] = 0.0f;
            }
        }

        // global max pool
        for (int kk = 0; kk < K; kk++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * K + kk];
                if (v > maxv) maxv = v;
            }
            pooled[kk] = maxv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int kk = 0; kk < K; kk++) sum += pooled[kk] * fc_w[kk * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```