"""online-logreg warm start (queue K99): the static half of experiments/drift_online.py run().
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no randomness)
Features exactly as drift_online.data(): byte b -> b / 255 * 8 - 4, then a constant 1 (bias). Logistic regression,
full-batch gradient descent from zeros, 300 steps, step 0.5, no penalty. Writes the d + 1 weights (d = card input
bytes; 16 + bias on drift) as little-endian float64 to weights.bin. infer.c continues from these weights online."""
import json, struct, sys

import numpy as np

STEPS, LR = 300, 0.5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    return np.hstack([X.astype(np.float64) / 255.0 * 8.0 - 4.0, np.ones((len(X), 1))])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = features(np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d))
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    w = np.zeros(d + 1)
    for _ in range(STEPS):
        w -= LR * X.T @ (1.0 / (1.0 + np.exp(-(X @ w))) - y) / len(X)
    open(sys.argv[4], "wb").write(w.astype("<f8").tobytes())


if __name__ == "__main__":
    main()
