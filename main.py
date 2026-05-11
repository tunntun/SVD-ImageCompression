from utils.loadGrayscaleImage import loadGrayScaleImage

TEST_PATH = './input/testImage.png'
SIZE = 256
imageMatrix = loadGrayScaleImage(TEST_PATH, SIZE)
print(imageMatrix)