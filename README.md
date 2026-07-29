# Unlimited OCR

本地 OCR 识别服务，基于百度 [Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR) 模型（~3B MoE），支持 DeepSeek 大模型润色排版和知识点报告生成。

## 功能

- **图片/PDF OCR** — 上传 JPG/PNG/PDF，高精度文字识别，输出 Markdown
- **Markdown 渲染** — 右侧面板实时渲染，支持表格、公式、图片
- **Mermaid 图表** — 知识报告中自动生成 Mermaid 流程图/关系图
- **大模型润色** — 接入 DeepSeek，OCR 完成后自动修正错别字、优化排版
- **知识点报告** — 一键生成结构化深度报告（目录 + 章节 + 图表）
- **历史记录** — localStorage 持久化，支持回看重载，最多 50 条
- **打包下载** — 结果 .md + 附件图片，zip 打包（`assets/` 子目录）
- **自动润色** — 设置 API Key 后，OCR 完成自动触发润色
- **API Key 持久化** — 浏览器 localStorage 保存，刷新不丢失

## 环境要求

- **Python** ≥ 3.10
- **GPU** NVIDIA 显存 ≥ 8GB（模型占用约 6.8GB）
- **CUDA** ≥ 12.0
- **DeepSeek API Key**（可选，用于润色和报告生成）

## 快速开始

```bash
git clone git@github.com:zjianwu261/myUnlimitedOCR.git
cd myUnlimitedOCR
python run.py
```

`run.py` 自动完成：
1. 创建虚拟环境 `.venv/`
2. 安装 PyTorch (CUDA 12.8) + 项目依赖
3. 下载 Unlimited-OCR 模型（约 6.4GB，仅首次，从 HuggingFace）
4. 启动服务 → 自动打开浏览器 `http://localhost:8000`

### 参数

```bash
python run.py --port 9000        # 指定端口
python run.py --no-browser       # 服务器模式（不打开浏览器）
```

## 项目结构

```
myUnlimitedOCR/
├── run.py              # 一键启动脚本
├── requirements.txt    # Python 依赖
├── README.md
├── .gitignore
├── source/             # 源代码
│   ├── server.py       # Flask API 服务（含完整 Web UI）
│   ├── download_model.py
│   └── unlimited-ocr.service  # systemd 模板
├── data/               # 运行时数据（gitignore）
│   ├── models/         # HuggingFace 模型缓存
│   └── outputs/        # OCR 识别结果
└── .venv/              # 虚拟环境（gitignore）
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/` | Web 界面（双栏布局 + 三个渲染标签） |
| `GET` | `/health` | 健康检查 + GPU 显存状态 |
| `POST` | `/ocr` | 图片 OCR（`multipart: image, mode`） |
| `POST` | `/ocr/pdf` | PDF OCR（`multipart: pdf, dpi`） |
| `POST` | `/polish` | DeepSeek 润色排版（`JSON: text, api_key, task_id`） |
| `POST` | `/report` | DeepSeek 生成知识报告（`JSON: text, api_key, task_id`） |
| `GET` | `/text/<task_id>` | 获取任务完整 .md 文本（含润色/报告） |
| `GET` | `/download/<task_id>/<filename>` | 下载单个文件或 zip 打包 |

## Web UI 说明

```
┌──────────────────────┬──────────────────────────────────┐
│  左侧面板 (360px)     │  右侧面板                         │
│                      │  [原始文本 │ 润色排版 │ 知识报告]   │
│  📤 上传区           │  [📦打包下载 📋复制 ✨润色 📝报告]  │
│  模式: Gundam/Base   │                                  │
│  ⚙ 设置 (API Key)   │  Markdown 渲染区                  │
│  GPU OCR 耗时        │  (支持表格/代码块/Mermaid/图片)    │
│                      │                                  │
│  📋 历史记录          │                                  │
│  ├ invoice.png       │                                  │
│  ├ document.pdf      │                                  │
│  └ ...               │                                  │
└──────────────────────┴──────────────────────────────────┘
```

三个标签页：
- **原始文本** — OCR 直接输出的 Markdown 渲染
- **润色排版** — DeepSeek 优化格式和可读性（自动触发）
- **知识报告** — DeepSeek 结构化深度报告，含 Mermaid 图表

## 开机自启（Linux systemd）

```bash
# 复制模板并修改路径
mkdir -p ~/.config/systemd/user/
cp source/unlimited-ocr.service ~/.config/systemd/user/
# 编辑文件，将 __PROJECT_DIR__ 和 __VENV_DIR__ 替换为实际路径
# 或直接使用以下内容：

cat > ~/.config/systemd/user/unlimited-ocr.service << 'EOF'
[Unit]
Description=Baidu Unlimited OCR API Service
After=network.target network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/home/maverick/Desktop/unlimitedOCR
ExecStart=/home/maverick/Desktop/unlimitedOCR/.venv/bin/python3 /home/maverick/Desktop/unlimitedOCR/source/server.py --host 0.0.0.0 --port 8000
Restart=always
RestartSec=10
Environment=PYTHONUNBUFFERED=1
Environment=PYTORCH_ALLOC_CONF=expandable_segments:True
NoNewPrivileges=yes
PrivateTmp=yes

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now unlimited-ocr
sudo loginctl enable-linger $USER   # 允许未登录时自启
```

## 显存优化

如果遇到 CUDA OOM，设置环境变量减少碎片化：

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

已在 systemd 服务中默认启用。

## 许可证

本项目基于 [百度 Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR) 模型，详见其许可条款。
