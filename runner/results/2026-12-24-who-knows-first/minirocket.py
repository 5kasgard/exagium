"""The table's reference row: MiniRocket (Dempster et al. 2021) with its ridge classifier, as aeon ships it, trained on the 4,000 training
windows and scored once on the 40,000 new windows. No cost limit, no choice made here. BUILT=<folder tasks/build.py wrote> python3 minirocket.py"""
import os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "..", "..", "tasks")]
import aeon
import anomaly
import recipes
from aeon.classification.convolution_based import MiniRocketClassifier

X, y = recipes.load()
model = MiniRocketClassifier(random_state=1).fit(X[:, None, :].astype(np.float32), y)   # aeon's defaults: 10,000 features
XN, YN = anomaly.generate(777101, 40000)
hit = np.concatenate([np.asarray(model.predict(XN[i:i + 4000, None, :].astype(np.float32))).astype(int) == YN[i:i + 4000] for i in range(0, len(YN), 4000)])
print("aeon", aeon.__version__, "accuracy", round(float(hit.mean()), 5), "anomalies found", round(float(hit[YN == 1].mean()), 4), "false alarms", round(float(1 - hit[YN == 0].mean()), 5))
