from utils.loadGrayscaleImage import loadGrayScaleImage
from SVD.formSymmetricMatrix import computeMatrixB
from SVD.jacobi import jacobiEigenDecomposition
from SVD.power import powerEigenDecomposition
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

powerEigenvalues, powerEigenvectors = powerEigenDecomposition(B, k=10)

print(powerEigenvalues)
print(powerEigenvectors.shape)


print("Jacobi:", jacobiEigenvalues[:10])
print("Power :", powerEigenvalues)
print("Difference:", jacobiEigenvalues[:10] - powerEigenvalues)
