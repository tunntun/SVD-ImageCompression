from PIL import Image
import numpy as np
import os

OUT_PATH = 'output/'

def saveImage(matrix: np.ndarray, filename: str) -> None:
  """Save a normalized image matrix as an 8-bit grayscale PNG."""
  path = OUT_PATH + filename
  os.makedirs(os.path.dirname(path), exist_ok=True)

  # Keep pixel values in the valid grayscale range before converting to bytes.
  matrix = np.clip(matrix, 0, 1)
  image = Image.fromarray((matrix * 255).astype(np.uint8))
  image.save(path)
