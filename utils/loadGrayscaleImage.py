from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

def loadGrayScaleImage(path:str, size:int)-> np.ndarray:
  rawImage = Image.open(path).convert('L') # First open the image and
  resizedImage = rawImage.resize((size, size))
  imageMatrix = np.array(resizedImage, dtype=np.float64) / 255.0
  return imageMatrix
