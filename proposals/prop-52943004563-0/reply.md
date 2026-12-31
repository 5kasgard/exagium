```hypothesis
Family label-conv1d: 1D CNN (8 filters × width 5, ReLU, global max-pool, linear) on de-quantized signal. Captures local temporal motifs (spike edges, level-shift ramps, frequency-change chirps) that per-position linear models miss. Only 66 learned weights (284 B), ~2.4k multiply-adds/item. If dev accuracy ≤ label-linear + 0.5%, the fixed kernel width or quantization noise drowns the temporal signal.
```
```python
"""label-conv1d: 1D conv (8×5) + ReLU + global max-pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
KERNEL, OUT_CH = 5, 8  # kernel size, output channels
MAGIC = 0x434E5631  # 'CNV1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64 and KERNEL == 5 and OUT_CH == 8 and C == 2

    # de-quantize: (byte/255)*8 - 4  ->  float32 [-4,4]
    X = (X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0)

    rng = np.random.default_rng(SEED)
    # He init for conv (fan_in=5), Xavier for fc
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (OUT_CH, KERNEL))).astype(np.float32)
    conv_b = np.zeros(OUT_CH, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / OUT_CH), (C, OUT_CH))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    x_col_shape = (BATCH, d - KERNEL + 1, KERNEL)  # (batch, 60, 5)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]                 # (b, 64)
            yy = y[idx]                # (b,)
            b = x.shape[0]
            # im2col via sliding window view (no copy)
            x_col = np.lib.stride_tricks.sliding_window_view(x, KERNEL, axis=1)  # (b, 60, 5)

            # forward
            out = np.einsum('bti,oi->bot', x_col, conv_w) + conv_b[None, :, None]  # (b, 8, 60)
            relu = np.maximum(out, 0)
            pool = np.max(relu, axis=2)                       # (b, 8)
            logits = pool @ fc_w.T + fc_b                      # (b, 2)

            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = (probs / b).astype(np.float32)           # (b, 2)

            # backward
            dfc_w = dlogits.T @ pool + L2 * fc_w                # (2, 8)
            dfc_b = dlogits.sum(axis=0)                         # (2,)
            dpool = dlogits @ fc_w                              # (b, 8)

            # max-pool backward (distribute to all max positions where relu>0)
            pool_keep = pool[:, :, None]                        # (b, 8, 1)
            mask = (relu == pool_keep) & (relu > 0)             # (b, 8, 60)
            denom = np.maximum(mask.sum(axis=2, keepdims=True), 1)
            drelu = mask * (dpool[:, :, None] / denom)          # (b, 8, 60)

            # ReLU backward
            dout = drelu * (out > 0)                            # (b, 8, 60)

            # conv backward
            dconv_w = np.einsum('bot,bti->oi', dout, x_col) + L2 * conv_w  # (8, 5)
            dconv_b = dout.sum(axis=(0, 2))                              # (8,)
            dx_col = np.einsum('bot,oi->bti', dout, conv_w)              # (b, 60, 5)
            # dx not needed

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    blob = struct.pack("<5i", MAGIC, d, KERNEL, OUT_CH, C)
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (8 filters x width 5) + ReLU + global max-pool + linear (2 classes).
 * Weights format: int32 magic(0x434E5631), d, kernel, out_ch, C; then float32 arrays.
 * Input record: d bytes (d=64). Output record: 1 byte class index. */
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
    int d = hd[1], kernel = hd[2], out_ch = hd[3], C = hd[4];
    if (d != 64 || kernel != 5 || out_ch != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (out_ch * kernel + out_ch + C * out_ch + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += out_ch * kernel;
    const float *conv_b = p; p += out_ch;
    const float *fc_w = p; p += C * out_ch;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64];
    float pool[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* de-quantize: (byte/255)*8 - 4 */
        for (int j = 0; j < d; j++) xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        /* conv + ReLU + global max-pool */
        for (int oc = 0; oc < out_ch; oc++) {
            float maxv = -1e30f;
            for (int t = 0; t <= d - kernel; t++) {
                float sum = conv_b[oc];
                for (int kk = 0; kk < kernel; kk++)
                    sum += xf[t + kk] * conv_w[oc * kernel + kk];
                if (sum > 0.0f && sum > maxv) maxv = sum;
            }
            pool[oc] = (maxv == -1e30f) ? 0.0f : maxv;
        }

        /* linear */
        float best_score = -1e30f; unsigned char best_cls = 0;
        for (int c = 0; c < C; c++) {
            float score = fc_b[c];
            for (int oc = 0; oc < out_ch; oc++) score += pool[oc] * fc_w[c * out_ch + oc];
            if (score > best_score) { best_score = score; best_cls = (unsigned char)c; }
        }
        put_rec(stdout, &best_cls, 1);
    }
    return 0;
}
```