from utils.loadGrayscaleImage import loadGrayScaleImage
from utils.saveImage import saveImage

from SVD.formSymmetricMatrix import computeMatrixB
from SVD.jacobi import jacobiEigenDecomposition
from SVD.power import powerEigenDecomposition
from SVD.leftSingularVectors import computeLeftSingularVectors
from SVD.reconstructRankK import reconstructRankK

import numpy as np

np.random.seed(42)

TEST_PATH = './input/testImage.png'
SIZE = 256

A = loadGrayScaleImage(TEST_PATH, SIZE)

B = computeMatrixB(A)

print("A shape:", A.shape)
print("B shape:", B.shape)

jacobiEigenvalues, jacobiEigenvectors = jacobiEigenDecomposition(B)

print(jacobiEigenvalues[:10])
print(jacobiEigenvectors.shape)

# powerEigenvalues, powerEigenvectors = powerEigenDecomposition(B, k=10)

# print(powerEigenvalues)
# print(powerEigenvectors.shape)


# print("Jacobi:", jacobiEigenvalues[:10])
# print("Power :", powerEigenvalues)
# print("Difference:", jacobiEigenvalues[:10] - powerEigenvalues)

singularValues = np.sqrt(np.maximum(jacobiEigenvalues, 0))
# print(singularValues)

V = jacobiEigenvectors
U = computeLeftSingularVectors(A, V, singularValues)
VT = V.T

print("U shape:", U.shape)
print("VT shape:", VT.shape)

A_k = reconstructRankK(U, singularValues, VT, k=20)

print("A_k shape:", A_k.shape)
print("Min:", A_k.min())
print("Max:", A_k.max())

saveImage(A_k, "compressed/compressed_k20.png")