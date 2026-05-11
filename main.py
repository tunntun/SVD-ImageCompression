from utils.loadGrayscaleImage import loadGrayScaleImage
from SVD.formSymmetricMatrix import computeMatrixB
from SVD.jacobi import jacobiEigenDecomposition

TEST_PATH = './input/testImage.png'
SIZE = 256

A = loadGrayScaleImage(TEST_PATH, SIZE)

B = computeMatrixB(A)

print("A shape:", A.shape)
print("B shape:", B.shape)

eigenvalues, eigenvectors = jacobiEigenDecomposition(B)

print(eigenvalues[:10])
print(eigenvectors.shape)
