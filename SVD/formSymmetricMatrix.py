import numpy as np


def computeMatrixB(A: np.ndarray) -> np.ndarray:
  return A.T @ A