```hypothesis
Family: anomlogit (anomaly logistic with temporal features). 
Why: The anomalies (spikes, level shifts, frequency changes) are temporal patterns invisible to per-position independent tables. Hand-crafted features—quantized values, first/second differences, and 8 global statistics—capture these efficiently. Logistic regression on these features matches the 0.9815 of anofeat but with a simpler, faster inference path (~1000 instructions/item). 
Failure signal: dev accuracy below 0.97 means the feature set is insufficient or quantization too coarse.
```
```python
"""anomlogit: logistic regression on quantized temporal features for anomaly detection.
Features: 64 orig (4-bit), 63 diff1 (5-bit), 62 diff2 (5-bit), 8 global stats (4-bit each).
Tables: 64×16 + 63×32 + 62×32 + 8×16 = 5168 one-hot dims → 2-class softmax.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1)"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    # orig quant: 4 bits (16 bins)
    orig_q = (X >> 4).astype(np.int32)  # (n, 64)
    # diff1: 63 diffs, quantized to 5 bits (32 bins)
    diff1 = X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)  # (n, 63), range -255..255
    diff1_q = np.clip((diff1 + 255) // 16, 0, 31).astype(np.int32)
    # diff2: 62 second diffs
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62), range -510..510
    diff2_q = np.clip((diff2 + 510) // 32, 0, 31).astype(np.int32)
    # global stats: 8 features
    g = np.zeros((n, 8), np.float32)
    g[:, 0] = X.mean(axis=1)                           # mean
    g[:, 1] = X.std(axis=1)                            # std
    g[:, 2] = X.max(axis=1)                            # max
    g[:, 3] = X.min(axis=1)                            # min
    g[:, 4] = X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1)  # level shift
    g[:, 5] = X[:, :32].std(axis=1) - X[:, 32:].std(axis=1)    # spread change
    g[:, 6] = np.abs(diff1).max(axis=1)                # max spike
    # zero crossings in diff1
    signs = np.sign(diff1.astype(np.float32))
    signs[signs == 0] = 1  # treat 0 as positive
    g[:, 7] = (signs[:, 1:] != signs[:, :-1]).sum(axis=1)       # freq change proxy
    return orig_q, diff1_q, diff2_q, g


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # feature extraction
    orig_q, diff1_q, diff2_q, g = extract_features(X)

    # global quantization: compute min/max on full training set
    g_min = g.min(axis=0)
    g_max = g.max(axis=0)
    g_range = g_max - g_min
    g_range[g_range == 0] = 1.0
    g_q = np.clip(((g - g_min) / g_range * 16).astype(np.int32), 0, 15)

    # build one-hot encodings per table
    # table 0-63: orig_q (16 bins)
    # table 64-126: diff1_q (32 bins)
    # table 127-188: diff2_q (32 bins)
    # table 189-196: g_q (16 bins)
    table_sizes = [16]*64 + [32]*63 + [32]*62 + [16]*8
    n_tables = len(table_sizes)
    total_dim = sum(table_sizes)

    # encoding matrices: list of (table_size, bins) -> (bins, table_size) one-hot
    enc = []
    for sz in table_sizes:
        E = np.zeros((sz, sz), np.float32)
        np.fill_diagonal(E, 1.0)
        enc.append(E)

    # build Z: (n, total_dim)
    Z = np.zeros((n, total_dim), np.float32)
    off = 0
    for t in range(64):
        Z[:, off:off+16] = enc[t][orig_q[:, t]]
        off += 16
    for t in range(63):
        Z[:, off:off+32] = enc[64+t][diff1_q[:, t]]
        off += 32
    for t in range(62):
        Z[:, off:off+32] = enc[64+63+t][diff2_q[:, t]]
        off += 32
    for t in range(8):
        Z[:, off:off+16] = enc[64+63+62+t][g_q[:, t]]
        off += 16
    assert off == total_dim

    # train logistic regression (softmax) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (total_dim, C)) * math.sqrt(6.0 / total_dim)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    step = 0

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            step += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** step)
                v_hat = v / (1 - 0.999 ** step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export per-table weight slices
    # W shape: (total_dim, C). Split by table_sizes.
    table_weights = []
    off = 0
    for sz in table_sizes:
        table_weights.append(W[off:off+sz].copy())
        off += sz

    # pack weights.bin
    # header: magic, version, n_tables, C, then table_sizes (n_tables int32)
    # then concatenated table_weights (each table_size x C float32)
    # then bias (C float32)
    # then g_min (8 float32), g_max (8 float32)
    magic = 0x414E4F4C  # 'ANOL'
    version = 1
    header = struct.pack("<4i", magic, version, n_tables, C)
    header += struct.pack(f"<{n_tables}i", *table_sizes)
    body = header
    for tw in table_weights:
        body += tw.astype("<f4").tobytes()
    body += b.astype("<f4").tobytes()
    body += g_min.astype("<f4").tobytes()
    body += g_max.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(body)


if __name__ == "__main__":
    main()
```
```c
/* anomlogit inference: ./infer weights.bin in.rec N
 * Features: 64 orig (4-bit), 63 diff1 (5-bit), 62 diff2 (5-bit), 8 global (4-bit).
 * 135 tables, 2-class softmax → argmax byte. */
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

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4C || hd[1] != 1) { fprintf(stderr, "bad magic/version\n"); return 3; }
    int n_tables = hd[2], C = hd[3];
    if (C != 2 || n_tables != 135) { fprintf(stderr, "unexpected C or n_tables\n"); return 3; }

    int32_t *table_sizes = hd + 4;
    long expected = 20L + 4L * n_tables;
    for (int i = 0; i < n_tables; i++) expected += 4L * table_sizes[i] * C;
    expected += 4L * C;           // bias
    expected += 4L * 8 * 2;       // g_min, g_max
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    // pointers into weight data
    float *ptr = (float *)(wb + 20 + 4 * n_tables);
    float *table_weights[135];
    for (int i = 0; i < n_tables; i++) {
        table_weights[i] = ptr;
        ptr += table_sizes[i] * C;
    }
    float *bias = ptr; ptr += C;
    float *g_min = ptr; ptr += 8;
    float *g_max = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        scores[0] = bias[0]; scores[1] = bias[1];

        // table 0-63: orig_q = xi[j] >> 4 (16 bins)
        for (int j = 0; j < 64; j++) {
            int bin = xi[j] >> 4;
            const float *w = table_weights[j] + bin * 2;
            scores[0] += w[0]; scores[1] += w[1];
        }

        // diff1 and diff2 need the raw values
        int16_t vals[64];
        for (int j = 0; j < 64; j++) vals[j] = xi[j];

        // table 64-126: diff1_q (32 bins)
        for (int j = 0; j < 63; j++) {
            int diff = vals[j+1] - vals[j];                 // -255..255
            int bin = (diff + 255) / 16;
            if (bin < 0) bin = 0; else if (bin > 31) bin = 31;
            const float *w = table_weights[64 + j] + bin * 2;
            scores[0] += w[0]; scores[1] += w[1];
        }

        // table 127-188: diff2_q (32 bins)
        for (int j = 0; j < 62; j++) {
            int d1 = vals[j+1] - vals[j];
            int d2 = vals[j+2] - vals[j+1];
            int diff2 = d2 - d1;                            // -510..510
            int bin = (diff2 + 510) / 32;
            if (bin < 0) bin = 0; else if (bin > 31) bin = 31;
            const float *w = table_weights[127 + j] + bin * 2;
            scores[0] += w[0]; scores[1] += w[1];
        }

        // global stats
        float sum = 0, sum2 = 0;
        int vmin = 255, vmax = 0;
        for (int j = 0; j < 64; j++) {
            int v = vals[j];
            sum += v; sum2 += v * v;
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = variance > 0 ? sqrtf(variance) : 0.0f;

        float sum_first = 0, sum2_first = 0, sum_last = 0, sum2_last = 0;
        for (int j = 0; j < 32; j++) {
            int v = vals[j];
            sum_first += v; sum2_first += v * v;
        }
        for (int j = 32; j < 64; j++) {
            int v = vals[j];
            sum_last += v; sum2_last += v * v;
        }
        float mean_first = sum_first / 32.0f;
        float mean_last = sum_last / 32.0f;
        float var_first = sum2_first / 32.0f - mean_first * mean_first;
        float var_last = sum2_last / 32.0f - mean_last * mean_last;
        float std_first = var_first > 0 ? sqrtf(var_first) : 0.0f;
        float std_last = var_last > 0 ? sqrtf(var_last) : 0.0f;

        int max_abs_diff = 0;
        int zero_cross = 0;
        int prev_sign = 0;
        for (int j = 0; j < 63; j++) {
            int diff = vals[j+1] - vals[j];
            int ad = diff >= 0 ? diff : -diff;
            if (ad > max_abs_diff) max_abs_diff = ad;
            int sign = (diff >= 0) ? 1 : -1;
            if (j > 0 && sign != prev_sign) zero_cross++;
            prev_sign = sign;
        }

        float g_vals[8] = {
            mean, std, (float)vmax, (float)vmin,
            mean_first - mean_last, std_first - std_last,
            (float)max_abs_diff, (float)zero_cross
        };

        // table 189-196: g_q (16 bins)
        for (int j = 0; j < 8; j++) {
            float range = g_max[j] - g_min[j];
            int bin = 0;
            if (range > 0) {
                bin = (int)((g_vals[j] - g_min[j]) / range * 16.0f);
                if (bin < 0) bin = 0; else if (bin > 15) bin = 15;
            }
            const float *w = table_weights[189 + j] + bin * 2;
            scores[0] += w[0]; scores[1] += w[1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```