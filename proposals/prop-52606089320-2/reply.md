```hypothesis
Anomaly types (spike, level shift, frequency change) are temporal patterns; a tiny 1D CNN with global max/avg pooling captures translation-invariant features more efficiently than per-position embeddings. The "anoconv" family uses 8 filters (kernel 5) + ReLU, global max/avg pool (16 features), and a linear head. It should exceed label-linear accuracy at ~3k instructions/item. Failure: if dev accuracy ≤ label-linear or instructions > 10k.
```
```python
import json, math, struct, sys
import numpy as np

K, F, SEED = 8, 5, 1
LR, L2, BATCH, EPOCHS = 1e-2, 1e-4, 64, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d = card["classes"], card["input"]["bytes"]
    X = (Xb.astype(np.float32) / 255.0) * 8.0 - 4.0
    N = X.shape[0]
    n_tune = N // 5
    Xtr, Xtu = X[:-n_tune], X[-n_tune:]
    ytr, ytu = y[:-n_tune], y[-n_tune:]
    rng = np.random.default_rng(SEED)
    Wc = rng.normal(0, math.sqrt(2.0/F), (K, F)).astype(np.float32)
    bc = np.zeros(K, np.float32)
    Wf = rng.normal(0, math.sqrt(2.0/(2*K)), (2*K, C)).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    out_len = d - F + 1
    for _ in range(EPOCHS):
        order = rng.permutation(len(Xtr))
        for s in range(0, len(Xtr), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xtr[idx], ytr[idx]
            B = xb.shape[0]
            conv = np.zeros((B, out_len, K), np.float32)
            for k in range(K):
                for i in range(out_len):
                    conv[:, i, k] = xb[:, i:i+F] @ Wc[k] + bc[k]
            np.maximum(conv, 0, out=conv)
            mx = conv.max(axis=1)
            av = conv.mean(axis=1)
            pooled = np.concatenate([mx, av], axis=1)
            logits = pooled @ Wf + bf
            maxlg = logits.max(axis=1, keepdims=True)
            exp = np.exp(logits - maxlg)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B
            grad_Wf = pooled.T @ grad_logits + L2 * Wf
            grad_bf = grad_logits.sum(0)
            grad_pooled = grad_logits @ Wf.T
            grad_mx, grad_av = grad_pooled[:, :K], grad_pooled[:, K:]
            grad_conv = np.zeros_like(conv)
            for k in range(K):
                midx = conv[:, :, k].argmax(axis=1)
                for b in range(B):
                    grad_conv[b, midx[b], k] += grad_mx[b, k]
            grad_conv += grad_av[:, None, :] / out_len
            grad_conv *= (conv > 0)
            grad_Wc = np.zeros_like(Wc)
            grad_bc = np.zeros_like(bc)
            for k in range(K):
                for i in range(out_len):
                    g = grad_conv[:, i, k]
                    grad_Wc[k] += (g[:, None] * xb[:, i:i+F]).sum(0)
                    grad_bc[k] += g.sum()
            grad_Wc += L2 * Wc
            grads = [grad_Wc, grad_bc, grad_Wf, grad_bf]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                mh = m / (1 - 0.9**t)
                vh = v / (1 - 0.999**t)
                p -= LR * mh / (np.sqrt(vh) + 1e-8)
    out = struct.pack("<5i", 0x414E4F43, d, K, F, C)
    out += Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    int out_len = d - F + 1;
    long expected = 20L + 4L*(K*F + K + 2*K*C + C);
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *Wc = (const float *)(hd + 5);
    const float *bc = Wc + K*F;
    const float *Wf = bc + K;
    const float *bf = Wf + 2*K*C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv = malloc(sizeof(float) * out_len * K);
    float *pooled = malloc(sizeof(float) * 2 * K);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        for (int ki = 0; ki < K; ki++) {
            const float *w = Wc + ki * F;
            float bias = bc[ki];
            for (int t = 0; t < out_len; t++) {
                float sum = bias;
                for (int f = 0; f < F; f++) sum += xf[t+f] * w[f];
                conv[t*K + ki] = sum > 0 ? sum : 0;
            }
        }
        for (int ki = 0; ki < K; ki++) {
            float mx = -1e30f, av = 0;
            for (int t = 0; t < out_len; t++) {
                float v = conv[t*K + ki];
                if (v > mx) mx = v;
                av += v;
            }
            pooled[ki] = mx;
            pooled[K+ki] = av / out_len;
        }
        for (int c = 0; c < C; c++) {
            float sum = bf[c];
            for (int p = 0; p < 2*K; p++) sum += pooled[p] * Wf[p*C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```