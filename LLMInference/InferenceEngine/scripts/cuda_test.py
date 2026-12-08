"""Minimal GPU activity capture validation, independent of vLLM."""
import torch

if __name__ == "__main__":
    a = torch.randn(2048, 2048, device="cuda")
    b = torch.randn(2048, 2048, device="cuda")
    for _ in range(100):
        c = a @ b
    torch.cuda.synchronize()
    print(c.shape)
