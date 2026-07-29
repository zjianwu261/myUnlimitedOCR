#!/usr/bin/env python3
"""从 ModelScope 下载 Unlimited-OCR 模型"""
import os, sys

print("[INFO] 从 ModelScope 下载 PaddlePaddle/Unlimited-OCR ...")
from modelscope import snapshot_download
model_dir = '/home/maverick/Desktop/unlimitedOCR/models'
os.makedirs(model_dir, exist_ok=True)
snapshot_download('PaddlePaddle/Unlimited-OCR', cache_dir=model_dir, revision='master')
print("[INFO] 下载完成!")
print(f"模型位置: {model_dir}")
