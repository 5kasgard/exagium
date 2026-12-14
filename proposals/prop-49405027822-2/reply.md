```hypothesis
Family: label-fm (Factorization Machine on 14 categorical fields, 256 values each, latent dim k=8).
Why: Captures all pairwise field interactions with O(d*k) parameters (d=14, k=8 → 112 per example), beating linear on tabular data where interactions matter (e.g., education × occupation). Inference is ~14*k=112 multiply-adds, similar to label-linear cost.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1000, the model is not an improvement.
```python
"""Factorization Machine for tabular label tasks with 14 byte fields (0..255).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x464D3130, d, k, C, bias, linear[d*256], emb[d*256*k] (all float32 little-endian)."""
import json, math, struct, sys
import numpy as np

SEED = 1
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.005, 0.002]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
VAL_FRAC = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(x_idx, bias, linear, emb, k):
    """x_idx: (B, d) uint8. Returns logits (B,)"""
    B, d = x_idx.shape
    # linear part
    lin = bias + np.sum(linear[np.arange(d)[None, :] * 256 + x_idx], axis=1)
    # interaction part
    emb_sum = np.zeros((B, k), dtype=np.float32)
    emb_sq_sum = np.zeros((B, k), dtype=np.float32)
    for i in range(d):
        e = emb[i, x_idx[:, i], :]  # (B, k)
        emb_sum += e
        emb_sq_sum += e * e
    inter = 0.5 * np.sum(emb_sum * emb_sum - emb_sq_sum, axis=1)
    return lin + inter

def train_fm(x_tr, y_tr, x_val, y_val, k, lr, epochs, rng):
    d = x_tr.shape[1]
    n_tr = x_tr.shape[0]
    # init
    bias = np.float32(0.0)
    linear = rng.uniform(-0.01, 0.01, (d * 256,)).astype(np.float32)
    emb = rng.uniform(-0.01, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_bias = v_bias = np.float32(0.0)
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    best_val = -1
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            xb = x_tr[idx]
            yb = y_tr[idx]
            B = xb.shape[0]
            # forward
            logits = fm_forward(xb, bias, linear, emb, k)
            probs = 1.0 / (1.0 + np.exp(-logits))
            # gradients
            dlogits = (probs - yb) / B  # (B,)
            # bias
            g_bias = np.sum(dlogits)
            # linear
            g_lin = np.zeros_like(linear)
            for i in range(d):
                vals = xb[:, i]
                np.add.at(g_lin, i * 256 + vals, dlogits)
            g_lin += L2 * linear
            # emb
            g_emb = np.zeros_like(emb)
            for i in range(d):
                vals = xb[:, i]
                e = emb[i, vals, :]  # (B, k)
                emb_sum_i = np.sum(e, axis=0)  # (k,)
                for b in range(B):
                    diff = dlogits[b] * (emb_sum_i - e[b])
                    g_emb[i, vals[b]] += diff
            g_emb += L2 * emb
            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            bias -= lr * (m_bias / (1 - beta1 ** t)) / (np.sqrt(v_bias / (1 - beta2 ** t)) + eps)
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= lr * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            emb -= lr * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)
        # validation
        val_logits = fm_forward(x_val, bias, linear, emb, k)
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        val_pred = (val_probs > 0.5).astype(np.int64)
        val_acc = np.mean(val_pred == y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = (bias.copy(), linear.copy(), emb.copy())
    return best_params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 14 and C == 2
    n = X.shape[0]
    val_size = int(n * VAL_FRAC)
    tr_size = n - val_size
    x_tr, y_tr = X[:tr_size], y[:tr_size]
    x_val, y_val = X[tr_size:], y[tr_size:]
    rng = np.random.default_rng(SEED)
    best_overall = None
    best_score = -1
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            epochs = min(MAX_EPOCHS, math.ceil(600000 / tr_size))
            params = train_fm(x_tr, y_tr, x_val, y_val, k, lr, epochs, rng)
            # evaluate on val
            bias, linear, emb = params
            val_logits = fm_forward(x_val, bias, linear, emb, k)
            val_probs = 1.0 / (1.0 + np.exp(-val_logits))
            val_pred = (val_probs > 0.5).astype(np.int64)
            val_acc = np.mean(val_pred == y_val)
            if val_acc > best_score:
                best_score = val_acc
                best_overall = (k, lr, params)
    # retrain on full data with best config
    k, lr, _ = best_overall
    epochs = min(MAX_EPOCHS, math.ceil(600000 / n))
    final_params = train_fm(X, y, X[:1], y[:1], k, lr, epochs, rng)  # dummy val
    bias, linear, emb = final_params
    # pack weights
    magic = 0x464D3130  # 'FM10'
    out = struct.pack("<4i", magic, d, k, C)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes (one per field). Output: 1 byte class (0/1). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D3130) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int k = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    int C = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24);
    if (d != 14 || C != 2 || k <= 0 || k > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *ptr = (const float *)(wb + 16);
    float bias = *ptr++;
    const float *linear = ptr; ptr += d * 256;
    const float *emb = ptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * k);
    float *emb_sq_sum = malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float logit = bias;
        for (int f = 0; f < k; f++) { emb_sum[f] = 0.0f; emb_sq_sum[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            logit += linear[j * 256 + v];
            const float *e = emb + (j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = e[f];
                emb_sum[f] += val;
                emb_sq_sum[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += emb_sum[f] * emb_sum[f] - emb_sq_sum[f];
        logit += 0.5f * inter;
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```