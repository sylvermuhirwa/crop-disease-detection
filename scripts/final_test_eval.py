"""FINAL evaluation on the sealed TEST set (Run 2, calibrated, thresholds frozen).

Run this ONCE. Whatever it prints is reported as is. No thresholds are changed afterwards.
Thresholds were chosen earlier on the validation set.
"""
import json
import numpy as np

NAMES = ["CBB", "CBSD", "CGM", "CMD", "Healthy"]
HEALTHY = 4
UNSURE_BELOW = 0.60     # below this confidence the app says "not sure"
HEALTHY_MIN = 0.80      # "Healthy" needs at least this confidence

data = np.load("results/eval_data.npz")
y = data["test_labels"]
T = json.load(open("results/calibration.json"))["Run 2"]

# Calibrated probabilities (same recipe as the app)
logp = np.log(np.clip(data["test_run2"], 1e-9, 1)) / T
logp -= logp.max(1, keepdims=True)
p = np.exp(logp)
p /= p.sum(1, keepdims=True)
pred, conf = p.argmax(1), p.max(1)
n = len(y)
diseased = y != HEALTHY

print(f"TEST SET: {n} photos (never used for training, model choice or thresholds)\n")

# 1. The model alone (every photo gets an answer)
print("1. Model alone, every photo answered")
print(f"   accuracy: {np.mean(pred == y):.3f}")
f1s = []
print(f"   {'class':8s} {'recall':>7} {'precision':>10} {'f1':>6} {'photos':>7}")
for c in range(5):
    tp = np.sum((pred == c) & (y == c))
    recall = tp / max(np.sum(y == c), 1)
    precision = tp / max(np.sum(pred == c), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    f1s.append(f1)
    print(f"   {NAMES[c]:8s} {recall:>7.3f} {precision:>10.3f} {f1:>6.3f} {np.sum(y == c):>7d}")
print(f"   macro-F1: {np.mean(f1s):.3f}")
print(f"   sick leaves called Healthy: {np.mean(pred[diseased] == HEALTHY) * 100:.1f}%  ({int(np.sum(pred[diseased] == HEALTHY))} of {int(diseased.sum())})\n")

# 2. With the app's "not sure" rules
needed = np.where(pred == HEALTHY, max(UNSURE_BELOW, HEALTHY_MIN), UNSURE_BELOW)
confident = conf >= needed
print("2. With the app's rules (not sure below 0.60, Healthy needs 0.80)")
print(f"   photos with a confident answer: {confident.mean() * 100:.1f}%")
print(f"   accuracy of those confident answers: {np.mean(pred[confident] == y[confident]) * 100:.1f}%")
print(f"   wrong confident answers per 100 photos: {np.mean(confident & (pred != y)) * 100:.1f}")
sick_healthy = np.sum(confident & (pred == HEALTHY) & diseased)
print(f"   sick leaves given a confident 'Healthy': {sick_healthy / diseased.sum() * 100:.1f}%  ({int(sick_healthy)} of {int(diseased.sum())})\n")

print("For comparison, the same rules on the VALIDATION set gave:")
print("   82.4% confident, 92.7% accuracy of confident answers, 6.0 wrong per 100, 0.7% sick leaves called Healthy")