"""vLLM과 독립적으로 GPU 활동이 수집되는지 확인하는 최소 검증 코드."""
import torch

if __name__ == "__main__":
    a = torch.randn(2048, 2048, device="cuda")
    b = torch.randn(2048, 2048, device="cuda")
    for _ in range(100):
        c = a @ b
    torch.cuda.synchronize()
    print(c.shape)
