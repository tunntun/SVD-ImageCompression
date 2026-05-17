import numpy as np

MAX_ITERATIONS = 10000

def powerIteration(
    A: np.ndarray,
    tolerance: float = 1e-10
) -> tuple[float, np.ndarray]:
    """Approximate the dominant eigenvalue and eigenvector of A."""

    dimension = A.shape[0]

    # Start from a random unit vector
    vector = np.random.rand(dimension)
    vector = vector / np.linalg.norm(vector)

    oldEigenvalue = 0.0

    for _ in range(MAX_ITERATIONS):
        newVector = A @ vector
        norm = np.linalg.norm(newVector)

        if norm == 0:
            break

        newVector = newVector / norm

        # Rayleigh quotient estimates the eigenvalue for the current vector.
        eigenvalue = newVector.T @ A @ newVector

        if abs(eigenvalue - oldEigenvalue) < tolerance:
            return eigenvalue, newVector

        vector = newVector
        oldEigenvalue = eigenvalue

    return oldEigenvalue, vector


def powerEigenDecomposition(
    A: np.ndarray,
    k: int,
    tolerance: float = 1e-10
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the top k eigenpairs using power iteration and deflation."""

    temp = A.copy().astype(float)

    eigenvalues = []
    eigenvectors = []

    for _ in range(k):
        eigenvalue, eigenvector = powerIteration(temp, tolerance)

        eigenvalues.append(eigenvalue)
        eigenvectors.append(eigenvector)

        # Deflation removes the eigenpair already found before the next pass.
        temp = temp - eigenvalue * np.outer(eigenvector, eigenvector)

    eigenvalues = np.array(eigenvalues)
    eigenvectors = np.array(eigenvectors).T

    return eigenvalues, eigenvectors
