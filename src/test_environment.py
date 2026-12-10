## This script checks the environment and prints the versions of the installed libraries.
import torch
import torchvision
import numpy as np
import pandas as pd
import matplotlib
import sklearn

print("========== ENVIRONMENT CHECK ==========")

# Python and PyTorch
print("PyTorch Version:", torch.__version__)
print("Torchvision Version:", torchvision.__version__)

# CUDA availability
print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA Version:", torch.version.cuda)
    print("GPU Name:", torch.cuda.get_device_name(0))

    # Test GPU computation
    x = torch.rand(3, 3).cuda()
    print("\nGPU Computation Test:")
    print(x)

    print("\nGPU Test Successful!")

else:
    print("CUDA is not available. Using CPU.")

# Other libraries
print("\nNumPy Version:", np.__version__)
print("Pandas Version:", pd.__version__)
print("Scikit-learn Version:", sklearn.__version__)

print("\nAll environment checks completed!")