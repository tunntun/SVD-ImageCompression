# SVD-ImageCompression

Implementation of grayscale image compression and denoising using Singular Value Decomposition (SVD).
The project manually constructs SVD using eigenvalue decomposition with both Jacobi Rotations and Power Iteration with Deflation methods.

---

# Project Structure

```text
SVD-ImageCompression/

├── output/
│   ├── compressed/
│   │   ├── jacobi/
│   │   │   └── reconstructed images across different k values
│   │   └── power/
│   │       └── reconstructed images across different k values
│   │
│   ├── noise/
│   │   └── Gaussian noisy image
│   │
│   ├── denoising/
│   │   └── denoised images across different k values
│   │
│   ├── plots/
│   │   └── MSE, Frobenius Error and PSNR plots
│   │
│   ├── results.csv
│   │   └── Compression results for Jacobi and Power methods
│   │
│   └── denoise_results.csv
│       └── Denoising experiment results
│
├── input/
│   └── testImage.png
│       └── Grayscale image used for testing
│
├── utils/
│   └── Utility functions for loading and saving images
│
├── SVD/
│   ├── formSymmetricMatrix.py
│   ├── jacobi.py
│   ├── power.py
│   ├── leftSingularVectors.py
│   └── reconstructRankK.py
│
├── analysis/
│   ├── metrics.py
│   └── plots.py
│
├── noise/
│   └── addNoise.py
│
├── main.py
│   └── Main execution pipeline
│
└── Report.pdf
    └── Homework report
```
