"""Largest eigenvector overlap of complex Ginibre matrices (E|X_ab|^2 = 1/N).

Usage:  python overlap_sim.py N samples seed out.npz
A file called STOP in the working directory ends the run early (results are kept).
Each row of the output describes one matrix:
  0  largest overlap / N^1.5
  1  overlap of the nearest neighbour of the maximiser / largest overlap
  2  distance from the maximiser to that neighbour * N^0.75
  3  |eigenvalue of the maximiser|^2
  4  second largest overlap / largest overlap
"""
import os
import sys
import time

import numpy as np

N, samples, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
out = sys.argv[4]
rng = np.random.default_rng([seed, N])
rows = []
t0 = time.time()
for s in range(samples):
    X = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2 * N)
    lam, V = np.linalg.eig(X)
    W = np.linalg.inv(V)
    O = np.sum(np.abs(V) ** 2, axis=0) * np.sum(np.abs(W) ** 2, axis=1)
    i = int(np.argmax(O))
    d = np.abs(lam - lam[i])
    d[i] = np.inf
    j = int(np.argmin(d))
    second = np.partition(O, -2)[-2]
    rows.append((O[i] / N ** 1.5, O[j] / O[i], d[j] * N ** 0.75, abs(lam[i]) ** 2, second / O[i]))
    if s % 200 == 199 or s == samples - 1 or os.path.exists("STOP"):
        np.savez(out, rows=np.array(rows), N=N, seed=seed)
        print(N, len(rows), round(time.time() - t0, 1), flush=True)
        if os.path.exists("STOP"):
            break
