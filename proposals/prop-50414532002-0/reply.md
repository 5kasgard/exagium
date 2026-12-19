```hypothesis
Family: label-proto (prototype-based anomaly detection). Learns 8 normal + 8 anomaly centroids via k-means on z-scored 64-sample windows; anomaly score = min distance to anomaly centroids minus min distance to normal centroids. Threshold tuned on last 20% of train. Should capture frequency-change patterns (nonlinear phase drift) that linear models miss, while staying ~1k FLOPs/item. Fails if anomalies are too diverse for 8 prototypes or if z-scoring destroys spike/shift signal.
```
```python
"""label-proto: prototype-based anomaly detector for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Exports: magic 0x50524F54, d, k_norm, k_anom, C, mean[d], sd[d],
         centroids_norm[k_norm][d], centroids_anom[k_anom][d], threshold (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_NORM = 8
K_ANOM = 8
KM_EPOCHS = 20
TUNE_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, k, rng, epochs=KM_EPOCHS):
    """Simple k-means++ init + Lloyd's algorithm. X: (n, d) float32."""
    n, d = X.shape
    # k-means++ initialization
    cents = np.zeros((k, d), np.float32)
    cents[0] = X[rng.integers(n)]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None, :] - cents[:i][None, :, :]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        cents[i] = X[rng.choice(n, p=probs)]
    # Lloyd iterations
    for _ in range(epochs):
        # Assign
        diff = X[:, None, :] - cents[None, :, :]  # (n, k, d)
        dist2 = np.sum(diff * diff, axis=2)       # (n, k)
        assign = np.argmin(dist2, axis=1)         # (n,)
        # Update
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, np.int32)
        for j in range(n):
            c = assign[j]
            new_cents[c] += X[j]
            counts[c] += 1
        for c in range(k):
            if counts[c] > 0:
                new_cents[c] /= counts[c]
            else:
                # Re-initialize empty cluster
                new_cents[c] = X[rng.integers(n)]
        if np.allclose(cents, new_cents):
            break
        cents = new_cents
    return cents


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Split: last 20% for tuning threshold
    tune_n = int(n * TUNE_FRAC)
    main_n = n - tune_n
    idx = np.arange(n)
    # File order: last 20% is tuning
    main_idx = idx[:main_n]
    tune_idx = idx[main_n:]

    # Compute mean/sd on main split only (for tuning phase)
    X_main = X_bytes[main_idx].astype(np.float64)
    mean = X_main.mean(axis=0)
    sd = X_main.std(axis=0)
    sd[sd == 0] = 1.0
    Z_main = (X_main - mean) / sd
    y_main = y[main_idx]

    # Separate normal/anomaly on main
    norm_main = Z_main[y_main == 0]
    anom_main = Z_main[y_main == 1]

    # K-means on main
    cents_norm = kmeans(norm_main.astype(np.float32), K_NORM, rng)
    cents_anom = kmeans(anom_main.astype(np.float32), K_ANOM, rng)

    # Tune threshold on tune split
    X_tune = X_bytes[tune_idx].astype(np.float64)
    Z_tune = (X_tune - mean) / sd
    y_tune = y[tune_idx]

    # Compute scores on tune
    def scores(Z):
        # Z: (m, d)
        diff_n = Z[:, None, :] - cents_norm[None, :, :]  # (m, k_norm, d)
        diff_a = Z[:, None, :] - cents_anom[None, :, :]  # (m, k_anom, d)
        dist2_n = np.sum(diff_n * diff_n, axis=2)  # (m, k_norm)
        dist2_a = np.sum(diff_a * diff_a, axis=2)  # (m, k_anom)
        min_n = np.min(dist2_n, axis=1)
        min_a = np.min(dist2_a, axis=1)
        return min_a - min_n  # negative => closer to anomaly

    s_tune = scores(Z_tune.astype(np.float32))

    # Find best threshold (max accuracy)
    best_acc = -1.0
    best_thr = 0.0
    # Search thresholds from percentiles of scores
    for thr in np.percentile(s_tune, np.arange(0, 101, 1)):
        pred = (s_tune < thr).astype(np.int64)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_thr = thr

    # Retrain on ALL data with best threshold
    X_all = X_bytes.astype(np.float64)
    mean_all = X_all.mean(axis=0)
    sd_all = X_all.std(axis=0)
    sd_all[sd_all == 0] = 1.0
    Z_all = (X_all - mean_all) / sd_all

    norm_all = Z_all[y == 0]
    anom_all = Z_all[y == 1]

    cents_norm = kmeans(norm_all.astype(np.float32), K_NORM, rng)
    cents_anom = kmeans(anom_all.astype(np.float32), K_ANOM, rng)

    # Export weights
    # magic, d, k_norm, k_anom, C
    hdr = struct.pack("<5i", 0x50524F54, d, K_NORM, K_ANOM, 2)
    # mean[d], sd[d]
    body = mean_all.astype("<f4").tobytes() + sd_all.astype("<f4").tobytes()
    # centroids_norm[k_norm][d], centroids_anom[k_anom][d]
    body += cents_norm.astype("<f4").tobytes() + cents_anom.astype("<f4").tobytes()
    # threshold
    body += struct.pack("<f", best_thr)

    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```
```c
/* label-proto infer: ./infer weights.bin in.rec N
 * Prototype-based anomaly detector. Input: 64-byte windows. Output: 1 byte class (0/1). */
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
    if (hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k_norm = hd[2], k_anom = hd[3], C = hd[4];
    if (d != 64 || k_norm <= 0 || k_anom <= 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * d * 2 + 4L * d * (k_norm + k_anom) + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *sd = mean + d;
    const float *cents_norm = sd + d;
    const float *cents_anom = cents_norm + (long)k_norm * d;
    const float *thr_ptr = cents_anom + (long)k_anom * d;
    float threshold = *thr_ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64];
    float min_n, min_a, dist2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Z-score
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / sd[j];
        }

        // Min distance to normal centroids
        min_n = 1e30f;
        for (int cn = 0; cn < k_norm; cn++) {
            dist2 = 0.0f;
            const float *c = cents_norm + (long)cn * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - c[j];
                dist2 += diff * diff;
            }
            if (dist2 < min_n) min_n = dist2;
        }

        // Min distance to anomaly centroids
        min_a = 1e30f;
        for (int ca = 0; ca < k_anom; ca++) {
            dist2 = 0.0f;
            const float *c = cents_anom + (long)ca * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - c[j];
                dist2 += diff * diff;
            }
            if (dist2 < min_a) min_a = dist2;
        }

        unsigned char pred = (min_a - min_n < threshold) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```