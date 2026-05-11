import numpy as np

def addGaussianNoise(A: np.ndarray, sigma: float) -> np.ndarray:
  noise = np.random.normal(0, sigma, A.shape)
  noisyA = A + noise

  return np.clip(noisyA, 0, 1)