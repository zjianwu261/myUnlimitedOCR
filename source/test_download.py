#!/usr/bin/env python3
"""测试脚本：下载并加载 Unlimited-OCR 模型，运行一次推理"""
import os
import sys
import time
import tempfile

import torch
from PIL import Image

MODEL_NAME = "baidu/Unlimited-OCR"

print("=" * 60)
print("  Unlimited OCR 模型下载 & 测试")
print("=" * 60)

# 1. 下载模型
print("\n[1/4] 下载 Tokenizer...")
from transformers import AutoTokenizer

t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
print(f"  Tokenizer 完成 ({time.time() - t0:.0f}s)")

# 2. 下载模型
print("\n[2/4] 下载模型权重 (首次约 5-7GB, 请耐心等待)...")
from transformers import AutoModel

t0 = time.time()
model = AutoModel.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    use_safetensors=True,
    torch_dtype=torch.bfloat16,
)
print(f"  模型下载完成 ({time.time() - t0:.0f}s)")

# 3. 移到 GPU
print("\n[3/4] 模型迁移到 GPU...")
model = model.eval().cuda()

allocated = torch.cuda.memory_allocated() / 1e9
total = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"  完成! 显存: {allocated:.1f}GB / {total:.1f}GB")

# 4. 测试推理
print("\n[4/4] 测试推理 — 生成一张纯色测试图片...")
test_img = Image.new("RGB", (640, 480), color=(255, 255, 255))
tmp_path = tempfile.mktemp(suffix=".png")
test_img.save(tmp_path)

output_dir = tempfile.mkdtemp(prefix="ocr_test_")
print(f"  测试图片: {tmp_path}")
print(f"  推理中...")

t0 = time.time()
model.infer(
    tokenizer,
    prompt="<image>document parsing.",
    image_file=tmp_path,
    output_path=output_dir,
    base_size=1024,
    image_size=640,
    crop_mode=True,
    max_length=4096,
    no_repeat_ngram_size=35,
    ngram_window=128,
    save_results=True,
)
print(f"  推理完成 ({time.time() - t0:.0f}s)")

# 输出结果
for f in sorted(os.listdir(output_dir)):
    fpath = os.path.join(output_dir, f)
    if f.endswith(".txt"):
        content = open(fpath).read()
        print(f"\n  结果 ({f}):")
        print(f"  {'-'*40}")
        for line in content.split("\n")[:20]:
            print(f"  | {line}")
        print(f"  {'-'*40}")

print("\n✅ 测试通过! 模型已就绪.")
print(f"   模型缓存: ~/.cache/huggingface/hub/")
print(f"\n启动服务: python server.py --port 8000")
