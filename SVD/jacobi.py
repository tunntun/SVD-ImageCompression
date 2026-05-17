import numpy as np

MAX_ITERATIONS = 10000

def jacobiEigenDecomposition(A: np.ndarray, tolerance: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
  """Find eigenvalues and eigenvectors of a symmetric matrix with Jacobi rotations."""
  temp = A.copy().astype(float)
  dimension = temp.shape[0]

  # Start wiht identity matrix size x size
  eigenvectors = np.eye(dimension)

  for _ in range(MAX_ITERATIONS):
    if not np.allclose(A, A.T):
      raise ValueError("NOT_SYMMETRIC")

    # Choose the largest non-diagonal entry so each rotation removes the strongest element
    off_diagonal = np.triu(np.abs(temp), 1)
    p, q = np.unravel_index(np.argmax(off_diagonal), temp.shape)

    if abs(temp[p, q]) < tolerance:
      break

    # Compute the rotation angle
    if temp[p, p] == temp[q, q]:
      theta = np.pi / 4
    else:
      theta = 0.5 * np.arctan2(
        2 * temp[p, q],
        temp[p, p] - temp[q, q]
      )

    c = np.cos(theta)
    s = np.sin(theta)

    J = np.eye(dimension)
    J[p, p] = c
    J[q, q] = c
    J[p, q] = -s
    J[q, p] = s

    # Apply the similarity transform while preserving eigenvalues.
    temp = J.T @ temp @ J

    eigenvectors = eigenvectors @ J

  eigenvalues = np.diag(temp)

  # Sort from largest to smallest
  sorted_indices = np.argsort(eigenvalues)[::-1]

  eigenvalues = eigenvalues[sorted_indices]
  eigenvectors = eigenvectors[:, sorted_indices]

  return eigenvalues, eigenvectors