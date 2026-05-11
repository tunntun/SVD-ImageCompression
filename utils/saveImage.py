from PIL import Image
import numpy as np
import os

OUT_PATH = 'output/compressed/'

def saveImage(matrix: np.ndarray, filename: str) -> None:
  path = OUT_PATH + filename
  os.makedirs(os.path.dirname(path), exist_ok=True)

  matrix = np.clip(matrix, 0, 1)
  image = Image.fromarray((matrix * 255).astype(np.uint8))
  image.save(path)