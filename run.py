#!/usr/bin/env python3
"""
Unlimited OCR — 一键启动脚本
用法: python run.py

自动完成:
  1. 创建虚拟环境（如不存在）
  2. 安装依赖（如需要）
  3. 下载模型（如未缓存）
  4. 启动 Web 服务
  5. 打开浏览器（桌面端）
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).parent.resolve()
VENV_DIR = PROJECT_ROOT / ".venv"
SOURCE_DIR = PROJECT_ROOT / "source"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = DATA_DIR / "outputs"

REQUIREMENTS = PROJECT_ROOT / "requirements.txt"


def cmd(cmdline: list[str], **kwargs):
    """运行命令，打印输出"""
    print(f"  → {' '.join(cmdline)}")
    return subprocess.run(cmdline, check=True, **kwargs)


def setup_venv():
    """创建虚拟环境并安装依赖"""
    python_bin = VENV_DIR / "bin" / "python3"
    if python_bin.exists():
        return python_bin

    print("[1/3] 创建虚拟环境 ...")
    cmd([sys.executable, "-m", "venv", str(VENV_DIR)])

    pip = str(VENV_DIR / "bin" / "pip")
    cmd([pip, "install", "--upgrade", "pip"])

    print("[2/3] 安装 PyTorch (CUDA) ...")
    cmd([pip, "install", "torch", "torchvision",
         "--index-url", "https://download.pytorch.org/whl/cu128"])

    print("[3/3] 安装项目依赖 ...")
    cmd([pip, "install", "-r", str(REQUIREMENTS)])

    return python_bin


def download_model(python_bin: Path):
    """检查并下载模型（如未缓存）"""
    check_script = r"""
from pathlib import Path
import os
hf = Path(os.environ.get('HF_HOME', Path.home()/'.cache/huggingface/hub'))
cached = list(hf.glob('models--baidu*'))
print('FOUND' if cached else 'NOT_FOUND')
"""
    result = subprocess.run(
        [str(python_bin), "-c", check_script],
        capture_output=True, text=True,
        env={**os.environ, "HF_HOME": str(DATA_DIR)},
    )
    if "FOUND" in result.stdout:
        print("[MODEL] 模型已缓存 ✓")
        return

    print("[MODEL] 模型未缓存，开始下载 (约 6.4GB，可能需要 10-20 分钟) ...")
    download_script = (
        "from transformers import AutoModel, AutoTokenizer;"
        "import torch;"
        "print('下载 Tokenizer ...');"
        "t=AutoTokenizer.from_pretrained('baidu/Unlimited-OCR', trust_remote_code=True);"
        "print('下载模型 (约 6.4GB) ...');"
        "m=AutoModel.from_pretrained('baidu/Unlimited-OCR', trust_remote_code=True,"
        "  use_safetensors=True, torch_dtype=torch.bfloat16);"
        "print('[DONE] 模型下载完成!')"
    )
    cmd([str(python_bin), "-c", download_script],
        env={**os.environ, "HF_HOME": str(DATA_DIR)})


def launch_server(python_bin: Path, host: str, port: int, no_browser: bool):
    """启动服务 & 打开浏览器"""
    server_script = SOURCE_DIR / "server.py"

    # 打开浏览器
    if not no_browser:
        import webbrowser
        url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"
        print(f"[BROWSER] 打开 {url}")
        webbrowser.open(url)

    print(f"[START] 服务启动: http://{host}:{port}")
    print(f"[START] 按 Ctrl+C 停止")
    os.chdir(PROJECT_ROOT)
    cmd([
        str(python_bin), str(server_script),
        "--host", host, "--port", str(port),
    ], env={**os.environ, "HF_HOME": str(DATA_DIR)})


def main():
    parser = argparse.ArgumentParser(
        description="Unlimited OCR — 一键启动",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python run.py                  # 启动服务 + 打开浏览器
  python run.py --no-browser     # 仅启动服务（服务器模式）
  python run.py --port 9000      # 指定端口
        """,
    )
    parser.add_argument("--host", default="0.0.0.0", help="监听地址 (默认 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="监听端口 (默认 8000)")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args()

    # 确保目录存在
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("  Unlimited OCR — 百度 OCR + DeepSeek 润色")
    print("=" * 55)

    # 1. 环境
    python_bin = setup_venv()

    # 2. 模型
    download_model(python_bin)

    # 3. 启动
    launch_server(python_bin, args.host, args.port, args.no_browser)


if __name__ == "__main__":
    main()
