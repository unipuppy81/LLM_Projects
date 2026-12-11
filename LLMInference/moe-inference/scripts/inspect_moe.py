"""MoE 실험 환경과 설치된 모델의 라우팅 관련 소스코드를 수집한다.

모델 가중치를 다운로드하거나 패키지를 설치하지 않는다.
스크립트 위치를 기준으로 결과를 저장하므로 현재 작업 경로에 의존하지 않는다.
"""

import ast
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch
import transformers

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = {
    "Mixtral": "mixtral/modeling_mixtral.py",
    "Qwen3-MoE": "qwen3_moe/modeling_qwen3_moe.py",
    "DeepSeek-V3": "deepseek_v3/modeling_deepseek_v3.py",
    "Granite-MoE": "granitemoe/modeling_granitemoe.py",
}


def package_version(name):
    """설치된 패키지의 버전을 조회하고 미설치 상태를 구분한다."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run_command(args):
    """환경 조회 명령의 출력과 종료 코드를 보존한다."""
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=60)
        return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"returncode": None, "stdout": "", "stderr": str(exc)}


def collect_environment():
    """GPU 접근 여부와 기존 실험 환경의 실제 버전을 기록한다."""
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        devices.append({"index": index, "name": props.name,
                        "memory_bytes": props.total_memory,
                        "compute_capability": [props.major, props.minor]})
    peer_access = []
    for src in range(len(devices)):
        for dst in range(len(devices)):
            if src == dst:
                continue
            try:
                access = torch.cuda.can_device_access_peer(src, dst)
                peer_access.append({"src": src, "dst": dst, "accessible": access})
            except Exception as exc:
                peer_access.append({"src": src, "dst": dst, "error": str(exc)})
    return {
        "python": sys.version, "python_executable": sys.executable,
        "platform": platform.platform(), "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_count": len(devices), "gpus": devices, "peer_access": peer_access,
        "distributed_available": torch.distributed.is_available(),
        "nccl_available": torch.distributed.is_nccl_available(),
        "packages": {name: package_version(name) for name in (
            "transformers", "vllm", "triton", "accelerate", "bitsandbytes",
            "huggingface-hub", "safetensors", "datasets")},
        "nvidia_smi": run_command(["nvidia-smi"]),
        "gpu_topology": run_command(["nvidia-smi", "topo", "-m"]),
    }


def collect_sources():
    """설치된 Transformers 소스에서 MoE 관련 클래스와 함수 원문을 추출한다."""
    source_root = Path(transformers.__file__).resolve().parent / "models"
    source_dir = RESULTS / "source_review"
    source_dir.mkdir(exist_ok=True)
    inventory = []
    for family, relative in MODELS.items():
        path = source_root / relative
        entry = {"family": family, "path": str(path), "symbols": []}
        if not path.is_file():
            entry["status"] = "missing"
            inventory.append(entry)
            continue
        raw = path.read_bytes()
        source = raw.decode("utf-8")
        lines = source.splitlines(keepends=True)
        entry["sha256"] = hashlib.sha256(raw).hexdigest()
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            entry.update(status="parse_error", error=str(exc))
            inventory.append(entry)
            continue
        chunks = []
        for node in tree.body:
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            name = node.name.lower()
            if not any(key in name for key in ("moe", "expert", "router", "routing", "dispatch", "combine", "load_balancing", "topk", "top_k", "gate")):
                continue
            # 모델 전체 클래스 대신 라우터, Expert, MoE 블록 등 관련 구현을 저장한다.
            if any(name.endswith(suffix) for suffix in ("pretrainedmodel", "forcausallm", "model", "forsequenceclassification", "fortokenclassification")):
                continue
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            end = node.end_lineno
            entry["symbols"].append({"name": node.name, "start_line": start, "end_line": end})
            chunks.append(f"\n# {node.name}: L{start}-L{end}\n" + "".join(lines[start-1:end]))
        filename = family.lower().replace("-", "_") + ".txt"
        (source_dir / filename).write_text(f"Source: {path}\nSHA256: {entry['sha256']}\n" + "\n".join(chunks), encoding="utf-8")
        entry.update(status="ok" if chunks else "no_matching_symbols", excerpt=filename)
        inventory.append(entry)
    return inventory


def main():
    """환경과 소스 인벤토리를 파일로 저장하고 핵심 결과를 출력한다."""
    for folder in ("results", "analysis", "images"):
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    env = collect_environment()
    sources = collect_sources()
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS / "source_review" / "inventory.json").write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")
    freeze = run_command([sys.executable, "-m", "pip", "freeze"])
    if freeze["returncode"] == 0:
        (ROOT / "constraints.txt").write_text(freeze["stdout"], encoding="utf-8")
    else:
        print("pip freeze failed:", freeze["stderr"])
    print("Python:", env["python_executable"])
    print("PyTorch:", env["torch"], "CUDA:", env["cuda_runtime"])
    print("Packages:", json.dumps(env["packages"]))
    print("CUDA available:", env["cuda_available"], "GPU count:", env["gpu_count"])
    for gpu in env["gpus"]:
        print(f"GPU {gpu['index']}: {gpu['name']}, {gpu['memory_bytes']/2**30:.2f} GiB")
    print("NCCL available:", env["nccl_available"], "(실제 통신 테스트는 미실행)")
    print("Peer access:", env["peer_access"])
    print(env["nvidia_smi"]["stdout"])
    for entry in sources:
        print(f"{entry['family']}: {entry['status']}")
        for symbol in entry["symbols"]:
            print(f"  {symbol['name']} L{symbol['start_line']}-{symbol['end_line']}")
    print("Output:", RESULTS)


if __name__ == "__main__":
    main()
