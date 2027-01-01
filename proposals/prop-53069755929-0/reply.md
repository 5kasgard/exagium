```hypothesis
We propose a 1D CNN family (label-cnn1d) with one convolutional layer (16 filters, kernel 5), ReLU, global max pooling, and a linear head. This architecture captures local anomaly patterns (spikes, level shifts, frequency changes) that a linear model misses, while staying extremely lightweight (~130 parameters, ~5k FLOPs/item). We expect higher dev accuracy than label-linear; if dev accuracy does not improve, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
OUT_CH = 16
KERNEL = 5
PAD = (KERNEL - 1) // 2
MAGIC = 0x434E4E31  # 'CNN1'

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
    C = card["classes"]
    n, d = X.shape
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std < 1e-8] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)  # (n, 64)

    # parameters
    # conv: (5, 16), bias (16,)
    Wc = (rng.normal(0, math.sqrt(2.0 / KERNEL), (KERNEL, OUT_CH))).astype(np.float32)
    bc = np.zeros(OUT_CH, np.float32)
    # linear: (16, 2), bias (2,)
    Wl = (rng.normal(0, math.sqrt(2.0 / OUT_CH), (OUT_CH, C))).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [Wc, bc, Wl, bl]
    names = ['Wc', 'bc', 'Wl', 'bl']
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # helper: forward pass returning logits and intermediates for backward
    def forward(Xb):
        # Xb: (b, 64)
        # padding
        Xp = np.pad(Xb, ((0,0),(PAD,PAD)), mode='constant')  # (b, 64+2*PAD)
        # sliding windows -> (b, 64, KERNEL)
        # use stride_tricks for speed
        from numpy.lib.stride_tricks import sliding_window_view
        patches = sliding_window_view(Xp, window_shape=KERNEL, axis=1)  # (b, 64, 5)
        # conv: (b, 64, 5) @ (5, 16) -> (b, 64, 16)
        Zc = patches @ Wc + bc  # (b, 64, 16)
        Ac = np.maximum(Zc, 0)  # ReLU
        # max pool over time axis (1)
        max_idx = Ac.argmax(axis=1)  # (b, 16)
        # gather
        b_idx = np.arange(Ac.shape[0])[:, None]
        c_idx = np.arange(OUT_CH)[None, :]
        Zp = Ac[b_idx, max_idx, c_idx]  # (b, 16)
        # linear
        logits = Zp @ Wl + bl  # (b, 2)
        return logits, Zc, Ac, max_idx, Zp, patches

    def loss_and_grad(Xb, yb):
        b = Xb.shape[0]
        logits, Zc, Ac, max_idx, Zp, patches = forward(Xb)
        # softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(b), yb] + 1e-12).mean()
        # gradient on logits
        dlogits = probs.copy()
        dlogits[np.arange(b), yb] -= 1.0
        dlogits /= b
        # linear grad
        dWl = Zp.T @ dlogits
        dbl = dlogits.sum(axis=0)
        dZp = dlogits @ Wl.T  # (b, 16)
        # max pool grad
        dAc = np.zeros_like(Ac)
        b_idx = np.arange(b)[:, None]
        c_idx = np.arange(OUT_CH)[None, :]
        dAc[b_idx, max_idx, c_idx] = dZp
        # ReLU grad
        dZc = dAc * (Zc > 0)
        # conv grad
        # patches: (b, 64, 5), dZc: (b, 64, 16)
        dWc = np.einsum('bij,bik->jk', patches, dZc)  # (5, 16)
        dbc = dZc.sum(axis=(0,1))
        # no need for input grad
        # L2 regularization
        dWc += L2 * Wc
        dbc += L2 * bc
        dWl += L2 * Wl
        dbl += L2 * bl
        return loss, [dWc, dbc, dWl, dbl]

    # training loop
    idx = np.arange(n)
    for ep in range(EPOCHS):
        rng.shuffle(idx)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            bidx = idx[s:s+BATCH]
            Xb = Xn[bidx]
            yb = y[bidx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss * len(bidx)
            batches += 1
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # if ep % 20 == 0:
        #     print(f"epoch {ep} loss {epoch_loss / n:.4f}", file=sys.stderr)

    # save weights
    # header: magic, d, C, OUT_CH, KERNEL
    hdr = struct.pack("<Iiiii", MAGIC, d, C, OUT_CH, KERNEL)
    # mean, std
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    # conv weight (5,16) row-major (filter major? we store as (5,16) so that in C we can do weight[filter][k] -> weight[filter*5 + k]? Let's store as (OUT_CH, KERNEL) for easier C access: filter major.
    # We'll transpose Wc to (OUT_CH, KERNEL)
    Wc_out = Wc.T  # (16,5)
    body += Wc_out.astype("<f4").tobytes()
    body += bc.astype("<f4").tobytes()
    # linear weight (16,2) already filter major
    body += Wl.astype("<f4").tobytes()
    body += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hd = (int32_t*)(wb + 4);
    int d = hd[0], C = hd[1], OUT_CH = hd[2], KERNEL = hd[3];
    if (d != 64 || C != 2 || OUT_CH != 16 || KERNEL != 5) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    int PAD = (KERNEL - 1) / 2;
    float *ptr = (float*)(hd + 4);
    float *mean = ptr; ptr += d;
    float *std  = ptr; ptr += d;
    float *Wc   = ptr; ptr += OUT_CH * KERNEL;  // [OUT_CH][KERNEL]
    float *bc   = ptr; ptr += OUT_CH;
    float *Wl   = ptr; ptr += OUT_CH * C;       // [OUT_CH][C]
    float *bl   = ptr; ptr += C;
    // validate size
    long expected = 4 + 4*4 + 4L*(d + d + OUT_CH*KERNEL + OUT_CH + OUT_CH*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        float xn[64];
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv + ReLU + max pool per filter
        float max_vals[16];
        for (int f = 0; f < OUT_CH; f++) {
            float maxv = -INFINITY;
            for (int t = 0; t < d; t++) {
                float sum = bc[f];
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) {
                        sum += xn[idx] * Wc[f * KERNEL + kk];
                    }
                }
                float val = sum > 0 ? sum : 0;
                if (val > maxv) maxv = val;
            }
            max_vals[f] = maxv;
        }
        // linear
        float scores[2] = {bl[0], bl[1]};
        for (int f = 0; f < OUT_CH; f++) {
            float mv = max_vals[f];
            scores[0] += mv * Wl[f * C + 0];
            scores[1] += mv * Wl[f * C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```