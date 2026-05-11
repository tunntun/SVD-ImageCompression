import numpy as np

def reconstructRankK(U: np.ndarray, singularValues: np.ndarray, VT: np.ndarray, k: int) -> np.ndarray:
  U_k = U[:, :k]
  Sigma_k = np.diag(singularValues[:k])
  VT_k = VT[:k, :]

  return U_k @ Sigma_k @ VT_k