import numpy as np


def computeMSE(original: np.ndarray, reconstructed: np.ndarray) -> float:
  """Return the average squared pixel error between two normalized images."""
  return np.mean((original - reconstructed) ** 2)


def computeRelativeFrobenius(original: np.ndarray, reconstructed: np.ndarray) -> float:
  """Return reconstruction error relative to the original image's Frobenius norm."""
  return np.linalg.norm(original - reconstructed, "fro") / np.linalg.norm(original, "fro")


def computePSNR(original: np.ndarray, reconstructed: np.ndarray, maxPixelValue: float = 1.0) -> float:
  """Compute peak signal-to-noise ratio in decibels."""
  mse = computeMSE(original, reconstructed)

  if mse == 0:
    return float("inf")

  return 10 * np.log10((maxPixelValue ** 2) / mse)


def getQualityLevel(k: int, r: int) -> str:
  """Label a rank choice relative to the maximum useful rank r."""
  if k <= 0.05 * r:
    return "low"
  elif k <= 0.20 * r:
    return "medium"
  else:
    return "high"
