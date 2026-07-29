# Unlimited OCR

本地 OCR 识别服务，基于百度 [Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR) 模型，支持 DeepSeek 大模型润色排版和知识点报告生成。

## 功能

- **图片/PDF OCR** — 上传 JPG/PNG/PDF，高精度文字识别
- **Markdown 渲染** — OCR 结果以 Markdown 格式呈现，表格/公式完整保留
- **大模型润色** — 接入 DeepSeek 自动修正错别字、优化排版
- **知识点报告** — 一键生成结构化深度报告（含 Mermaid 图表）
- **历史记录** — localStorage 持久化，支持回看重载
- **打包下载** — 结果 + 附件 zip 下载

## 环境要求

- **Python** ≥ 3.10
- **GPU** NVIDIA 显存 ≥ 8GB（模型占用约 6.8GB）
- **CUDA** ≥ 12.0

## 快速开始

```bash
# 1. 克隆项目
git clone <repo-url> unlimitedOCR
cd unlimitedOCR

# 2. 一键启动
python run.py
```

`run.py` 会自动完成：
1. 创建虚拟环境 `.venv/`
2. 安装 PyTorch (CUDA) + 项目依赖
3. 下载 Unlimited-OCR 模型（约 6.4GB，仅首次）
4. 启动服务 → 打开浏览器 `http://localhost:8000`

### 参数

```
python run.py --port 9000        # 指定端口
python run.py --no-browser       # 服务器模式（不打开浏览器）
```

## 项目结构

```
unlimitedOCR/
├── run.py              # 一键启动脚本
├── requirements.txt    # Python 依赖
├── README.md
├── .gitignore
├── source/             # 源代码
│   ├── server.py       # Flask API 服务
│   ├── download_model.py
│   └── unlimited-ocr.service  # systemd 模板
├── data/               # 运行时数据（gitignore）
│   ├── models/         # HuggingFace 模型缓存
│   └── outputs/        # OCR 识别结果
└── .venv/              # 虚拟环境
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `GET` | `/` | Web 界面 |
| `GET` | `/health` | 健康检查 + GPU 状态 |
| `POST` | `/ocr` | 图片 OCR（`multipart: image`） |
| `POST` | `/ocr/pdf` | PDF OCR（`multipart: pdf`） |
| `POST` | `/polish` | 润色排版（`JSON: text, api_key`） |
| `POST` | `/report` | 生成知识报告（`JSON: text, api_key`） |
| `GET` | `/text/<task_id>` | 获取任务完整文本 |
| `GET` | `/download/<task_id>/...` | 下载结果文件 |

## 开机自启（Linux systemd）

```bash
# 用户级服务
mkdir -p ~/.config/systemd/user/
cp source/unlimited-ocr.service ~/.config/systemd/user/
# 修改 ExecStart 路径为实际路径
systemctl --user daemon-reload
systemctl --user enable --now unlimited-ocr

# 允许用户开机自启（无需登录）
sudo loginctl enable-linger $USER
```

## DeepSeek 润色

在页面中点击 `⚙ 设置` 输入 DeepSeek API Key（sk-xxx），之后：
- OCR 完成后**自动润色**
- 点击 `📝 生成报告` 产出结构化知识点报告
- API Key 保存在浏览器 localStorage

## 许可证

本项目基于 [百度 Unlimited-OCR](https://huggingface.co/baidu/Unlimited-OCR) 模型，详见其许可条款。
