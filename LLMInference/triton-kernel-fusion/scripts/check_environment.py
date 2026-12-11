"""기존 PyTorch 및 Triton 환경에서 GPU 벡터 덧셈 커널의 실행을 검증한다."""
import torch
import triton
import triton.language as tl


# 프로그램마다 BLOCK개의 원소를 읽어 덧셈 결과를 저장한다.
@triton.jit
def add_kernel(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # 전체 원소 수를 벗어나는 메모리 접근을 방지한다.
    mask = offsets < N

    x = tl.load(X + offsets, mask=mask, other=0)
    y = tl.load(Y + offsets, mask=mask, other=0)
    tl.store(Z + offsets, x + y, mask=mask)


# 실제 실행 환경의 버전과 GPU 정보를 출력한다.
print("PyTorch:", torch.__version__)
print("Triton:", triton.__version__)
print("CUDA Runtime:", torch.version.cuda)
print("GPU:", torch.cuda.get_device_name(0))

# 동일한 난수 시드와 입력 크기를 사용한다.
torch.manual_seed(42)

N = 4096
BLOCK = 256

# 세 가지 정밀도에서 커널을 실행하고 PyTorch 결과와 비교한다.
for dtype in [torch.float32, torch.float16, torch.bfloat16]:
    x = torch.randn(N, device="cuda", dtype=dtype)
    y = torch.randn_like(x)
    z = torch.empty_like(x)

    add_kernel[(triton.cdiv(N, BLOCK),)](
        x, y, z, N, BLOCK
    )

    # GPU 연산이 끝날 때까지 기다린 뒤 오차를 계산한다.
    torch.cuda.synchronize()

    reference = x + y
    error = (z.float() - reference.float()).abs().max().item()

    # 상대 오차와 절대 오차 허용값을 모두 0으로 지정한다.
    torch.testing.assert_close(z, reference, rtol=0, atol=0)

    print(f"{dtype}: Max Error={error}, PASS")

print("Triton Kernel Test: PASS")
