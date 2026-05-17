import matplotlib.pyplot as plt
import os


def plotMetric(xValues, yValues, xlabel, ylabel, title, outputPath):
  """Save a simple line plot for a metric measured across k values."""
  os.makedirs(os.path.dirname(outputPath), exist_ok=True)

  plt.figure()
  plt.plot(xValues, yValues, marker="o")
  plt.xlabel(xlabel)
  plt.ylabel(ylabel)
  plt.title(title)
  plt.grid(True)
  plt.savefig(outputPath)
  plt.close()
