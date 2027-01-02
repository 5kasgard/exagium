```hypothesis
Family: label-tcn1 (1D temporal CNN with global pooling). Anomalies are local temporal patterns (spikes, frequency shifts) that per-byte features miss; a tiny 1D conv (8 filters, kernel 5) + global avg pool + linear head captures them with ~100 params. If dev accuracy <= label-linear, the signal is too weak or anomalies not local.
```
```python
"""label-tcn1: 1D conv (8 filters, kernel 5) + global avg pool + linear. Deterministic, numpy only.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: magic 0x54434E31, d=64, H=8, K=5, C=2; float32 mean[d], std[d], Wconv[H][K], bconv[H], Wout[H][C], bout[C]."""
import json, math, struct, sys
import numpy as np

H, K, C = 8, 5, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # [n, d]

    # init conv: He init for ReLU
    Wconv = (rng.normal(0, math.sqrt(2.0 / K), (H, K)).astype(np.float32))
    bconv = np.zeros(H, np.float32)
    # init output: Xavier
    Wout = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    bout = np.zeros(C, np.float32)

    params = [Wconv, bconv, Wout, bout]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # [b, d]
            yy = y[idx]          # [b]

            # conv1d: pad same (reflect not needed, use zero pad)
            b = x.shape[0]
            pad = K // 2
            xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')  # [b, d+2*pad]
            # compute conv
            h = np.zeros((b, d, H), np.float32)
            for i in range(K):
                h += xp[:, i:i+d, None] * Wconv[None, i, :]  # broadcast
            h += bconv
            h = np.maximum(h, 0)  # ReLU

            # global avg pool
            g = h.mean(axis=1)  # [b, H]

            # output
            logits = g @ Wout + bout  # [b, C]
            # softmax + cross entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_out = probs / b  # [b, C]

            # grads
            gWout = g.T @ grad_out + L2 * Wout
            gbout = grad_out.sum(axis=0)
            g_pool = grad_out @ Wout.T  # [b, H]
            g_h = g_pool[:, None, :] / d  # [b, 1, H]
            g_h = g_h * (h > 0)  # ReLU grad
            gWconv = np.zeros_like(Wconv)
            gbconv = np.zeros_like(bconv)
            for i in range(K):
                gWconv[i] = (xp[:, i:i+d].T @ g_h[:, 0, :]).sum(axis=0)  # wait, shape mismatch
            # Let's do it properly:
            # g_h shape [b, d, H], xp shape [b, d+2*pad]
            # Wconv[K, H]
            # gWconv[i] = sum_b sum_d xp[b, d+i] * g_h[b, d, :]  -> [H]
            # Actually g_h is [b, d, H], xp is [b, d+2*pad]
            # For each filter h_idx, gWconv[i, h_idx] = sum_b sum_d xp[b, d+i] * g_h[b, d, h_idx]
            gWconv = np.zeros((K, H), np.float32)
            for i in range(K):
                xp_slice = xp[:, i:i+d]  # [b, d]
                # xp_slice.T @ g_h[:,:,h] for each h
                gWconv[i] = (xp_slice.T @ g_h).sum(axis=0)  # [H]
            gbconv = g_h.sum(axis=(0,1))

            grads = [gWconv, gbconv, gWout, gbout]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x54434E31  # 'TCN1'
    out = struct.pack("<5i", magic, d, H, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wconv.astype("<f4").tobytes()
    out += bconv.astype("<f4").tobytes()
    out += Wout.astype("<f4").tobytes()
    out += bout.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 infer: ./infer weights.bin in.rec N
 * 1D conv (H=8, K=5) + ReLU + global avg pool + linear -> 2 classes. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || H != 8 || K != 5 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L*(d + d + H*K + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wconv = sd + d;
    const float *bconv = Wconv + H * K;
    const float *Wout = bconv + H;
    const float *bout = Wout + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *hp = malloc((d + K - 1) * sizeof(float));  // padded input
    float *h = malloc(d * H * sizeof(float));
    float *pool = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // pad (zero)
        int pad = K / 2;
        memset(hp, 0, (d + 2*pad) * sizeof(float));
        memcpy(hp + pad, xn, d * sizeof(float));

        // conv + ReLU
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < H; f++) {
                float acc = bconv[f];
                for (int kk = 0; kk < K; kk++) {
                    acc += hp[j + kk] * Wconv[f * K + kk];
                }
                h[j * H + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global avg pool
        for (int f = 0; f < H; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += h[j * H + f];
            pool[f] = sum / d;
        }

        // output
        for (int c = 0; c < C; c++) {
            float acc = bout[c];
            for (int f = 0; f < H; f++) acc += pool[f] * Wout[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```