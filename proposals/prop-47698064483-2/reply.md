```hypothesis
Factorization Machines (label-fm) capture pairwise feature interactions via low-rank embeddings (k=4), which are critical for Adult's mix of categorical and ordinal features. The model adds only O(d*k) inference work (14 columns × 4 = 56 multiply-adds per item) over a linear baseline while modeling non-additive effects. If dev accuracy does not exceed label-linear's 0.8524, the hypothesis fails.
```

```python
import json, struct, sys, math
import numpy as np

SEED = 1
K = 4
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 20

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    n_features = d * 256
    rng = np.random.default_rng(SEED)
    w = np.zeros(n_features, dtype=np.float32)
    V = (rng.normal(0, 0.01, (n_features, K))).astype(np.float32)

    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    indices = np.arange(n)
    for _ in range(EPOCHS):
        rng.shuffle(indices)
        for start in range(0, n, BATCH):
            batch_idx = indices[start:start+BATCH]
            xb = X[batch_idx]
            yb = y[batch_idx]
            bsz = len(yb)

            linear = np.zeros(bsz, dtype=np.float32)
            sum_v = np.zeros((bsz, K), dtype=np.float32)
            sum_v2 = np.zeros((bsz, K), dtype=np.float32)

            for j in range(d):
                feat_idx = xb[:, j] + j * 256
                linear += w[feat_idx]
                sum_v += V[feat_idx]
                sum_v2 += V[feat_idx] * V[feat_idx]

            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
            logits = linear + interaction
            logits = np.clip(logits, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)

            grad_w = np.zeros_like(w)
            grad_V = np.zeros_like(V)

            for j in range(d):
                feat_idx = xb[:, j] + j * 256
                np.add.at(grad_w, feat_idx, grad)
                for s in range(bsz):
                    f = feat_idx[s]
                    g = grad[s]
                    if g != 0.0:
                        grad_V[f] += g * (sum_v[s] - V[f])

            grad_w += L2 * w
            grad_V += L2 * V

            t += 1
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)

            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, n_features)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);

    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wbuf;
    if (hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];
    int K = hd[2];
    int n_features = hd[3];
    if (d != 14 || n_features != d * 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)n_features * 4 + (size_t)n_features * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *w = (float*)(wbuf + 16);
    float *V = w + n_features;

    unsigned char *xbuf = NULL;
    if (N > 0) {
        xbuf = slurp(argv[2], &nx);
    }
    long pos = 0;

    float *sum_v = (float*)malloc(K * sizeof(float));
    float *sum_v2 = (float*)malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *rec = next_rec(xbuf, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "record %ld: expected %d bytes, got %u\n", i, d, k); return 3; }

        float linear = 0.0f;
        for (int j = 0; j < K; j++) {
            sum_v[j] = 0.0f;
            sum_v2[j] = 0.0f;
        }

        for (int j = 0; j < d; j++) {
            int feat = j * 256 + rec[j];
            linear += w[feat];
            float *v = V + (size_t)feat * K;
            for (int kk = 0; kk < K; kk++) {
                float val = v[kk];
                sum_v[kk] += val;
                sum_v2[kk] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            interaction += sum_v[kk] * sum_v[kk] - sum_v2[kk];
        }
        interaction *= 0.5f;
        float logit = linear + interaction;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sum_v);
    free(sum_v2);
    if (xbuf) free(xbuf);
    free(wbuf);
    return 0;
}
```