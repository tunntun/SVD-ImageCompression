from utils.loadGrayscaleImage import loadGrayScaleImage
from utils.saveImage import saveImage

from SVD.formSymmetricMatrix import computeMatrixB
from SVD.jacobi import jacobiEigenDecomposition
from SVD.power import powerEigenDecomposition
from SVD.leftSingularVectors import computeLeftSingularVectors
from SVD.reconstructRankK import reconstructRankK

from analysis.metrics import computeMSE, computePSNR, computeRelativeFrobenius, getQualityLevel
from analysis.plots import plotMetric

import numpy as np
import pandas as pd

np.random.seed(42)

TEST_PATH = './input/testImage.png'
SIZE = 256
results = []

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

  mse = computeMSE(A, A_k)
  frobenius = computeRelativeFrobenius(A, A_k)
  quality = getQualityLevel(k, min(A.shape))

  results.append({
    'method': 'jacobi',
    'k': k,
    'MSE': mse,
    'Frobenius': frobenius,
    'quality_level': quality
  })

# Power Method
powerEigenvalues, powerEigenvectors = powerEigenDecomposition(B, k=max(k_values))

powerSingularValues = np.sqrt(np.maximum(powerEigenvalues, 0))
powerV = powerEigenvectors
powerU = computeLeftSingularVectors(A, powerV, powerSingularValues)
powerVT = powerV.T

for k in k_values:
  A_k = reconstructRankK(powerU, powerSingularValues, powerVT, k)
  filename = f'power/compressed_k{k}.png'
  saveImage(A_k, filename)

  mse = computeMSE(A, A_k)
  frobenius = computeRelativeFrobenius(A, A_k)
  quality = getQualityLevel(k, min(A.shape))

  results.append({
    'method': 'power',
    'k': k,
    'MSE': mse,
    'Frobenius': frobenius,
    'quality_level': quality
  })

resultsDf = pd.DataFrame(results)
resultsDf.to_csv('./output/results.csv', index=False)

print('Saved: ./output/results.csv')

jacobiDf = resultsDf[resultsDf['method'] == 'jacobi']
powerDf = resultsDf[resultsDf['method'] == 'power']

plotMetric(
  jacobiDf['k'],
  jacobiDf['MSE'],
  'k',
  'MSE',
  'Jacobi: MSE vs k',
  './output/plots/jacobi_mse_vs_k.png'
)

plotMetric(
  jacobiDf['k'],
  jacobiDf['Frobenius'],
  'k',
  'Relative Frobenius Error',
  'Jacobi: Frobenius Error vs k',
  './output/plots/jacobi_frobenius_vs_k.png'
)

plotMetric(
  powerDf['k'],
  powerDf['MSE'],
  'k',
  'MSE',
  'Power Method: MSE vs k',
  './output/plots/power_mse_vs_k.png'
)

plotMetric(
  powerDf['k'],
  powerDf['Frobenius'],
  'k',
  'Relative Frobenius Error',
  'Power Method: Frobenius Error vs k',
  './output/plots/power_frobenius_vs_k.png'
)