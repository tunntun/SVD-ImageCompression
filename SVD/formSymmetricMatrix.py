import numpy as np

def computeMatrixB(A: np.ndarray) -> np.ndarray:
  """Compute B= A^T A, the symmetric matrix"""
  return A.T @ A
