import platform
import torch
import torchvision
import sklearn
import streamlit

print("Architecture:", platform.machine())
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Streamlit:", streamlit.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

x = torch.randn(100, 100, device=device)
y = x @ x

print("Selected device:", device)
print("Tensor test passed:", y.shape)
