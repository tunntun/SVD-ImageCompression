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

jacobiEigenvalues, jacobiEigenvectors = jacobiEigenDecomposition(B)

singularValues = np.sqrt(np.maximum(jacobiEigenvalues, 0))

V = jacobiEigenvectors
U = computeLeftSingularVectors(A,V,singularValues)
VT = V.T

k_values = [5, 10, 20, 50, 100, 200]

for k in k_values:
  A_k = reconstructRankK(U, singularValues, VT, k)
  filename = f'jacobi/compressed_k{k}.png'
  saveImage(A_k, filename)

# Power Method
powerEigenvalues, powerEigenvectors = powerEigenDecomposition(B, k=max(k_values))

powerSingularValues = np.sqrt(np.maximum(powerEigenvalues, 0))
powerV = powerEigenvectors
powerU = computeLeftSingularVectors(A, powerV, powerSingularValues)
powerVT = powerV.T

for k in k_values:
  A_k = reconstructRankK(powerU, powerSingularValues, powerVT, k)
  filename = f"power/compressed_k{k}.png"
  saveImage(A_k, filename)