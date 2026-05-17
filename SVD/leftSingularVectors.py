import numpy as np

def computeLeftSingularVectors(A:np.ndarray, V, singularValues):
  """Compute left singular vectors using u_i = A v_i / sigma_i."""
  U_columns = []

  for i in range(len(singularValues)):
    sigma = singularValues[i]

    if sigma > 1e-10:
      u_i = (A @ V[:, i]) / sigma
    else:
      # Because near-zero singular value cannot be used as a divisor.
      u_i = np.zeros(A.shape[0])

    U_columns.append(u_i)

  return np.array(U_columns).T
