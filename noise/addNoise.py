import numpy as np

def addGaussianNoise(A: np.ndarray, sigma: float) -> np.ndarray:
  """Add zero-mean Gaussian noise to the image matrix"""
  noise = np.random.normal(0, sigma, A.shape)
  noisyA = A + noise

  # Clip values so the noisy image is still a valid normalized grayscale image.
  return np.clip(noisyA, 0, 1)
