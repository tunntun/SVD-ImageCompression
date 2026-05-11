from utils.loadGrayscaleImage import loadGrayScaleImage
from SVD.formSymmetricMatrix import computeMatrixB

TEST_PATH = './input/testImage.png'
SIZE = 256

A = loadGrayScaleImage(TEST_PATH, SIZE)

B = computeMatrixB(A)

print("A shape:", A.shape)
print("B shape:", B.shape)
