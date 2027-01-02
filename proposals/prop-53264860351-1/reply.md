```hypothesis
RVFL (Random Vector Functional Link) network: fixed random hidden layer (ReLU) with direct input-output connections, output weights via ridge regression. No backprop, deterministic, trains in one linear solve. Optdigits' 64 ordinal pixels suit random projection; direct links capture linear structure. Tuning H in {128,256,512} and lambda on last 20% of train. Expect >0.980 accuracy at ~20k Ir/item (H=256), beating GBDT's 0.9791 at 41k. Failure if accuracy <=0.975 or cost >=40k.
```
```python
import json, math, struct, sys
import numpy as np

H_CHOICES = [128, 256, 512]
LAMBDA_CHOICES = [1e-3, 1e-2, 1e-1, 1.0]
BASE_SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    n_all = len(y_all)

    for t in types:
        if t != "ordinal":
            raise ValueError("Only ordinal features supported")

    n_tune = n_all // 5
    n_train_tune = n_all - n_tune
    X_train, X_tune = X_all[:n_train_tune], X_all[n_train_tune:]
    y_train, y_tune = y_all[:n_train_tune], y_all[n_train_tune:]

    mu = X_train.mean(axis=0).astype(np.float64)
    sd = X_train.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    tables_train = ((np.arange(256, dtype=np.float64) - mu[:, None]) / sd[:, None]).astype(np.float32)

    Z_train = tables_train[np.arange(d), X_train.T].T
    Z_tune = tables_train[np.arange(d), X_tune.T].T
    k = d

    Y_train = np.eye(C, dtype=np.float32)[y_train]
    Y_tune = np.eye(C, dtype=np.float32)[y_tune]

    best_acc = -1.0
    best_H = H_CHOICES[0]
    best_lambda = LAMBDA_CHOICES[0]
    best_W = None
    best_b = None

    for hi, H in enumerate(H_CHOICES):
        for li, lam in enumerate(LAMBDA_CHOICES):
            seed = BASE_SEED + hi * 100 + li
            rng = np.random.default_rng(seed)
            W = rng.normal(0, 1/math.sqrt(k), size=(k, H)).astype(np.float32)
            b = np.zeros(H, np.float32)

            H_train = np.maximum(Z_train @ W + b, 0)
            H_tune = np.maximum(Z_tune @ W + b, 0)

            Zaug_train = np.hstack([Z_train, H_train])
            Zaug_tune = np.hstack([Z_tune, H_tune])

            A = Zaug_train.T @ Zaug_train
            A.flat[::k+H+1] += lam
            B = Zaug_train.T @ Y_train
            try:
                beta = np.linalg.solve(A, B)
            except np.linalg.LinAlgError:
                beta = np.linalg.lstsq(A, B, rcond=None)[0]

            scores = Zaug_tune @ beta
            pred = scores.argmax(axis=1)
            acc = (pred == y_tune).mean()

            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_lambda = lam
                best_W = W.copy()
                best_b = b.copy()

    mu_full = X_all.mean(axis=0).astype(np.float64)
    sd_full = X_all.std(axis=0).astype(np.float64)
    sd_full[sd_full == 0] = 1.0
    tables_full = ((np.arange(256, dtype=np.float64) - mu_full[:, None]) / sd_full[:, None]).astype(np.float32)
    Z_full = tables_full[np.arange(d), X_all.T].T

    H_full = np.maximum(Z_full @ best_W + best_b, 0)
    Zaug_full = np.hstack([Z_full, H_full])
    Y_full = np.eye(C, dtype=np.float32)[y_all]

    A = Zaug_full.T @ Zaug_full
    A.flat[::k+best_H+1] += best_lambda
    B = Zaug_full.T @ Y_full
    beta = np.linalg.solve(A, B)

    out = struct.pack("<5if", 0x4C465652, d, k, best_H, C, best_lambda)
    out += tables_full.astype('<f4').tobytes()
    out += best_W.astype('<f4').tobytes()
    out += best_b.astype('<f4').tobytes()
    out += beta.astype('<f4').tobytes()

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

static unsigned char *slurp(const char *p, long *n)