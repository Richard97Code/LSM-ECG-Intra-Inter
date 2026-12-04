# Execution environment

The following package versions and hardware configuration were recorded from the `LSMPySpike` Conda environment used for the local analysis and plotting workflow.

| Component | Version |
| --- | --- |
| Operating system | Windows, 64-bit |
| Python | 3.10.14 |
| PyTorch | 2.4.0 |
| snnTorch | 1.0.0 |
| NumPy | 1.23.5 |
| SciPy | 1.15.1 |
| pandas | 2.3.3 |
| scikit-learn | 1.7.2 |
| Matplotlib | 3.10.9 |
| WFDB | 4.1.2 |
| tqdm | 4.70.0 |
| joblib | 1.4.2 |
| CUDA reported by PyTorch | 11.8 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

`requirements.txt` lists the versions for the complete workflow. `requirements_analysis.txt` is a subset for analysis and figure generation from saved predictions, without PyTorch, snnTorch, WFDB or GPU requirements. The package lists specify versions rather than platform-specific Conda builds or a complete transitive dependency lockfile.
