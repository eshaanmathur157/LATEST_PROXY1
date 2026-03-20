# In a separate script or notebook:
import torch

test_neg = torch.load("test_negative_3.pt")
print(f"Test negative shape: {test_neg.shape}")

# Find the pool (you'll need to match by some identifier)
# Once found, print its values:
pool_idx = 2  # You need to find which index this pool is at
print(f"Pool data from .pt file:\n{test_neg[pool_idx]}")