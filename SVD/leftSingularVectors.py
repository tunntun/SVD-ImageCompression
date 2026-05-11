import numpy as np

def computeLeftSingularVectors(A:np.ndarray, V, singularValues):
  U_columns = []

  for i in range(len(singularValues)):
    sigma = singularValues[i]

    if sigma > 1e-10:
      u_i = (A @ V[:, i]) / sigma
    else:
      u_i = np.zeros(A.shape[0])

    U_columns.append(u_i)

  return np.array(U_columns).T