from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

def loadGrayScaleImage(path:str, size:int)-> np.ndarray:
  """Load an image, convert it to grayscale, resize it, and normalize pixels."""
  rawImage = Image.open(path).convert('L')
  resizedImage = rawImage.resize((size, size))

  # Convert 0-255 pixel and normalize the iamge matrix
  imageMatrix = np.array(resizedImage, dtype=np.float64) / 255.0
  return imageMatrix
