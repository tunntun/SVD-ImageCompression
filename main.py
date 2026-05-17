from utils.loadGrayscaleImage import loadGrayScaleImage
from utils.saveImage import saveImage

from SVD.formSymmetricMatrix import computeMatrixB
from SVD.jacobi import jacobiEigenDecomposition
from SVD.power import powerEigenDecomposition
from SVD.leftSingularVectors import computeLeftSingularVectors
from SVD.reconstructRankK import reconstructRankK

from analysis.metrics import computeMSE, computePSNR, computeRelativeFrobenius, getQualityLevel
from analysis.plots import plotMetric

from noise.addNoise import addGaussianNoise

import numpy as np
import pandas as pd

np.random.seed(42)

TEST_PATH = './input/testImage.png'
SIZE = 256
results = []

# Load the input image as a grayscale matrix and normalized.
A = loadGrayScaleImage(TEST_PATH, SIZE)

# Build the symmetric matrix B=A^TA
B = computeMatrixB(A)

# Full eigen decomposition with the Jacobi method.
jacobiEigenvalues, jacobiEigenvectors = jacobiEigenDecomposition(B)

singularValues = np.sqrt(np.maximum(jacobiEigenvalues, 0))

# Convert eigenvectors of A^T A into the SVD factors A = U Sigma V^T.
V = jacobiEigenvectors
U = computeLeftSingularVectors(A,V,singularValues)
VT = V.T

k_values = [5, 10, 20, 50, 100, 200]

# Reconstruct images from k_values and analyze MSE and Frobenius and save output/results.csv
for k in k_values:
  A_k = reconstructRankK(U, singularValues, VT, k)
  filename = f'compressed/jacobi/compressed_k{k}.png'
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

# Power Method: Second eigen decomposition methods
powerEigenvalues, powerEigenvectors = powerEigenDecomposition(B, k=max(k_values))

powerSingularValues = np.sqrt(np.maximum(powerEigenvalues, 0))
# Convert eigenvectors of A^T A into the SVD factors A = U Sigma V^T for power method
powerV = powerEigenvectors
powerU = computeLeftSingularVectors(A, powerV, powerSingularValues)
powerVT = powerV.T

# Reconstruct images from k_values and analyze MSE and Frobenius and append output/result.csv
for k in k_values:
  A_k = reconstructRankK(powerU, powerSingularValues, powerVT, k)
  filename = f'compressed/power/compressed_k{k}.png'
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

# Save the numeric comparison between Jacobi and power-method compression.
resultsDf.to_csv('./output/results.csv', index=False)

print('Saved: ./output/results.csv')

jacobiDf = resultsDf[resultsDf['method'] == 'jacobi']
powerDf = resultsDf[resultsDf['method'] == 'power']
# plot the MSE & Frobenius for Jacobi and Power method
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

sigma = 0.10
k_values = [5, 10, 20, 50, 100, 200]

# Add noise to input image
noisyA = addGaussianNoise(A, sigma)
#noisy image
# Load the noisy image as a grayscale matrix and normalized.
saveImage(noisyA, "noise/noisy_sigma010.png")

# Build the symmetric matrix B=A^TA
B_noisy = computeMatrixB(noisyA)

# Full eigen decomposition with the Jacobi method.
noisyEigenvalues, noisyEigenvectors = jacobiEigenDecomposition(B_noisy)

noisySingularValues = np.sqrt(np.maximum(noisyEigenvalues, 0))

# Convert noisy eigenvectors of A^T A into the SVD factors A = U Sigma V^T.
noisyV = noisyEigenvectors
noisyU = computeLeftSingularVectors(noisyA, noisyV, noisySingularValues)
noisyVT = noisyV.T

psnrNoisy = computePSNR(A, noisyA)

print("PSNR noisy:", psnrNoisy)

bestPSNR = -1
bestK = None
bestImage = None

denoiseResults = []

for k in k_values:
  print(f"Denoising k = {k}")

  # Lower ranks suppress noise, but ranks that are too low also remove detail.
  denoisedA = reconstructRankK(noisyU, noisySingularValues, noisyVT, k)

  mseDenoised = computeMSE(A, denoisedA)
  psnrDenoised = computePSNR(A, denoisedA)

  saveImage(denoisedA, f"denoising/denoised_sigma010_k{k}.png")

  denoiseResults.append({
    "sigma": sigma,
    "k": k,
    "MSE_noisy": computeMSE(A, noisyA),
    "PSNR_noisy": psnrNoisy,
    "MSE_denoised": mseDenoised,
    "PSNR_denoised": psnrDenoised
  })

  # Track the rank that gives the strongest PSNR against the clean image.
  if psnrDenoised > bestPSNR:
    bestPSNR = psnrDenoised
    bestK = k
    bestImage = denoisedA

saveImage(bestImage, f"denoising/best_sigma010_k{bestK}.png")

print("Best k:", bestK)
print("Best PSNR:", bestPSNR)

denoiseDf = pd.DataFrame(denoiseResults)

denoiseDf["k_optimal"] = bestK

denoiseDf.to_csv("output/denoise_results.csv", index=False)

print("Saved: output/denoise_results.csv")
plotMetric(
  denoiseDf['k'],
  denoiseDf['PSNR_denoised'],
  'k',
  'PSNR (dB)',
  'Denoising: PSNR vs k',
  './output/plots/denoising_psnr_vs_k.png'
)
