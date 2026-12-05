<div align="center">
  <img src="website/public/tonggu-logo.png" alt="TongGuOCR logo" width="120" />

  # TongGuOCR

  **面向中文历史文献的版面感知·词元增强 OCR 多模态大模型**

  [![论文](https://img.shields.io/badge/arXiv-2608.07917-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2608.07917)
  [![项目主页](https://img.shields.io/badge/Project-Page-2563EB?style=for-the-badge&logo=googlechrome&logoColor=white)](https://jzzh2004.github.io/TongGuOCR)
  [![在线演示](https://img.shields.io/badge/Online-Demo-F97316?style=for-the-badge&logo=gradio&logoColor=white)](https://guji-ocr.com)

  [![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=1F2937)](https://huggingface.co/jzzh2004/TongGuOCR)
  [![ModelScope 国际站](https://img.shields.io/badge/ModelScope-624AFF?style=for-the-badge&logo=modelscope&logoColor=white)](https://modelscope.ai/models/jzzh2004/TongGuOCR)

  [English](README.md) · 简体中文
</div>

## 📰 最新动态

- **[2026-10]** 提供推理代码与评测工具。
- **[2026-08]** 论文发布于 arXiv。

## 📖 项目简介

TongGuOCR 面向中文历史文献识别，重点处理复杂版面、生僻字和多种阅读顺序。一次识别通常会经过版面分析、分块和文字识别几个步骤：

- **版面感知预处理**：检测旋转文本行，并用动态规划将相邻文本行整理成识别块，在保留上下文的同时减少不同区域之间的干扰。
- **词元增强识别**：为生僻字提供单字词元表示，并用行间转移词元（如 `<left|up>`）记录阅读顺序。

仓库目前开放的是 Demo 使用的大模型及其推理、评测代码。Demo 中使用的小模型 pipeline 由多个组件组成，这些组件暂不随仓库开源。

<div align="left">
  <img src="website/public/paper-assets/figures/figure-2.png" alt="TongGuOCR 总览" width="90%">
</div>

## 📊 实验结果

| 基准 | AR ↑ | CR ↑ | NED ↓ | RO-ED ↓ |
| :--- | ---: | ---: | ---: | ---: |
| MTHv2 | **97.93** | **98.33** | **2.05** | **1.51** |
| M5HisDoc | **93.76** | **94.46** | **6.15** | **3.49** |

更多对比结果和实验设置请参考[论文](https://arxiv.org/abs/2608.07917)。

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `tongguocr/` | 推理管线：版面检测、分块、裁剪和 OCR 后端 |
| [evaluation/](evaluation/README.zh-CN.md) | 数据集适配、统一指标入口及 RO-ED 本地实现 |
| `tools/` | 安装、权重下载、服务启动；开发检查放在 `tools/dev/` |
| `requirements/` | 主推理环境依赖 |
| `weights/` | 本地权重位置，Git 仅跟踪目录占位文件 |
| `tests/`、`evaluation/tests/` | 推理协议与评测回归测试 |
| [website/](website/README.zh-CN.md) | 独立项目主页，使用 Node.js 构建 |

## 安装与权重

下面的组合已经在 Linux 环境中验证过：Python 3.10、PyTorch 2.10.0（CUDA 12.8）、
Transformers 5.3.0，以及支持 bf16 的 NVIDIA GPU。显存需求会随图片尺寸和推理后端变化，
目前没有给出最低显存配置。建议为权重、运行环境和安装文件预留约 20 GB 磁盘空间；
如果启用 vLLM，还需要额外空间。NVIDIA 驱动需要支持所使用的 CUDA 运行时，测试机器使用的是驱动 575.64 和 RTX A6000。

```bash
git clone https://github.com/jzzh2004/TongGuOCR.git
cd TongGuOCR
bash tools/setup_env.sh
conda activate tongguocr
```

安装完成后，从 [Hugging Face](https://huggingface.co/jzzh2004/TongGuOCR) 下载最终 Stage 3 权重：

```bash
bash tools/download_weights.sh huggingface
```

如果 Hugging Face 访问不稳定，也可以改用
[ModelScope 国际站](https://modelscope.ai/models/jzzh2004/TongGuOCR)：

```bash
python -m pip install modelscope
bash tools/download_weights.sh modelscope
```

ModelScope 的权重地址是 `modelscope.ai`，不是 `modelscope.cn`。
脚本将七个 OCR 文件放入 `weights/ocr/`，检测权重放入
`weights/layout/finetune_infer.pth`；也可将本地副本放到这些路径。

检测器依赖编译后的 `mmcv-full` 扩展。安装脚本会优先使用 `wheels/` 中的兼容轮子，
找不到时再使用本地 CUDA 工具链编译，这一步可能需要几分钟。需要使用 Python 包镜像时，可以设置 `PIP_INDEX`。

## 识别

```bash
python -m tongguocr -i <images_dir> -o output/
python -m tongguocr -i <page.jpg> -o output/ --print-result
# 可选：--limit 10、--no-visualize、--config config.yaml
```

| 输出 | 内容 |
| --- | --- |
| `texts/<page>.txt` | 识别文本；24 个 relation token 均替换为换行 |
| `pages/<page>.json` | 版面、分块、识别文本和每块原始解码 |
| `visuals/<page>.jpg` | 版面和分块可视化 |
| `block_crops/<page>/` | 送入识别器的裁剪图 |

例如，`甲乙<left|up>丙丁` 转换为 `甲乙\n丙丁`。
换行直接沿用模型输出，不会再根据检测行数或标点二次切分。

### 可选 vLLM 后端

```bash
bash tools/setup_vllm_env.sh
GPU_IDS=0 bash tools/serve_vllm.sh  # 终端 1
python -m tongguocr -i <images_dir> -o output/ --backend vllm  # 终端 2
```

同一页的全部裁剪图通过一次批量请求提交，每个裁剪图对应独立会话，
由 vLLM 在服务端调度。配置和显存设置见 [vLLM 使用说明](docs/vllm.zh-CN.md)。

## 评测

```bash
python -m pip install -r evaluation/requirements_eval.txt
bash evaluation/run_eval.sh \
  --dataset m5 \
  --run-dir output/ \
  --dataset-root /path/to/M5 \
  --output-dir eval_out/m5
```

AR、CR、NED、F1、Precision、Recall、BLEU 和 RO-ED 使用同一份识别文本，
统一写入 **`eval_out/m5/metrics.json`**。MTHv2 使用 `--dataset mthv2`。
评测可直接使用推理环境，也可以使用 CPU 环境。
数据集格式和指标定义见[评测说明](evaluation/README.zh-CN.md)，数据集不随仓库分发。

## 引用

```bibtex
@article{zhou2026tongguocr,
  title   = {TongGuOCR: A Layout-Aware and Token-Augmented OCR MLLM for Chinese Historical Documents},
  author  = {Zhou, Zhongheng and Sun, Yi and He, Huiguo and Zhang, Yuyi and Zhang, Peirong and Fang, Yulin and Peng, Dezhi and Liao, Minghui and Jin, Lianwen},
  journal = {arXiv preprint arXiv:2608.07917},
  year    = {2026}
}
```

## 许可

代码、TongGuOCR 自有 OCR 改动及检测权重使用 [Apache-2.0](LICENSE)；
GLM-OCR 基座模型保留 MIT 条款。许可范围与来源说明见
[第三方声明](THIRD_PARTY_NOTICES.zh-CN.md)。
