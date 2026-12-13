# 图文多模态检索 · NumPy CLIP + FastAPI

用纯 NumPy 复现 OpenCLIP ViT-B/32 的双塔编码器，再把它做成一个真正能用的图文检索网页：
输入一句英文描述去找图片，或者上传一张图片去找它的英文描述。

本项目是 Python 程序设计课程的 Final Project（结课项目）：用 NumPy 复现 CLIP 双塔，
再把它做成一个能用的图文检索网页。

## 目录结构

```
.
├── model/                    # 纯 NumPy 的 CLIP 实现
│   ├── image_encoder.py      # 图像塔（TODO-01 ~ TODO-06，本人完成）
│   ├── text_encoder.py       # 文本塔（TODO-07，本人完成）
│   ├── clip.py               # 相似度、对称损失、排序（TODO-08 ~ TODO-09，本人完成）
│   ├── preprocess_image.py   # 课程提供：缩放、中心裁剪、归一化
│   ├── preprocess_text.py    # 课程提供：BPE 分词与 77 长度编码
│   ├── helpers.py            # 课程提供：数值辅助
│   ├── test.py               # 课程提供：参考比对与十案例检查
│   ├── demo_data/            # 十张演示图、caption、参考特征
│   ├── openclip.npz          # 不随仓库提供，见下文
│   └── COURSE-README.md      # 课程原版说明（保留作来源记录）
├── web/                      # 检索网页
│   ├── app.py                # FastAPI：图库、检索、上传、分数图
│   ├── templates/index.html  # 页面
│   └── static/               # 样式与前端逻辑
├── report/                   # 实验报告（LaTeX 源码、插图与 PDF）
│   ├── main.tex
│   ├── main.pdf
│   └── figs/
└── requirements.txt
```

## 环境

Python 3.9 及以上。模型部分只需要 NumPy 与 Pillow；网页部分额外需要 FastAPI、Uvicorn、
python-multipart 与 Matplotlib。

```bash
python -m pip install -r requirements.txt
```

## 准备权重

`model/openclip.npz` 约 585 MB，超过 GitHub 单文件限制，因此没有放进仓库。
请从课程发布的 project4 学生包里把 `openclip.npz` 复制到 `model/` 目录下：

```
model/
└── openclip.npz
```

权重只用于本地推理，不需要 GPU，也不需要联网。

## 一、跑通模型

```bash
cd model
python -B test.py --check
```

正常情况下会输出：

```
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.29e-05
T2I-01 PASS ...
...
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

也可以单独试一次检索：

```bash
python -B test.py --text "a panda"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
```

## 二、启动网页

```bash
cd web
python -m uvicorn app:app --host 127.0.0.1 --port 8765
```

打开 <http://127.0.0.1:8765>。首次启动会把十张演示图编码一遍并缓存到 `web/storage/`，
约 7 秒；之后启动约 0.6 秒。

页面功能：

- **英文文字**：输入 `a panda`、`a vintage car` 等描述，返回最匹配的图片；
- **上传图片**：上传本地图片，返回最匹配的英文描述；也可以直接点图库示例图；
- **分数图**：下方柱状图按图库行号画出每一行的余弦相似度，最高的一根标成橙色。

接口一览：

| 方法 | 路径 | 作用 |
| --- | --- | --- |
| GET | `/` | 页面 |
| POST | `/api/search` | `{mode, query, image_id, top_k}`，返回排序结果 |
| POST | `/api/upload` | 上传一张查询图片，返回 `image_id` |
| GET | `/api/chart.png` | 按图库行号画分数图 |
| GET | `/media/...` | 图片文件 |

## 实现要点

- 图片 `[B,3,224,224]` 切成 49 个 `32×32` patch，加 CLS 后进 12 层、12 头的图像塔，
  取 CLS 投影到 512 维并单位化；
- 文字补到 77 个 token，进 12 层、8 头的文本塔，用因果掩码后取 EOT 位置，投影并单位化；
- 两座塔共用同一份微调权重，所以图片向量与文字向量可以直接点积；
- 图库把图片、原文和两组 512 维向量分开存：JSON 存可显示的内容，`features.npz` 存向量；
- 检索就是一次矩阵乘法加稳定排序：文搜图比图像特征列，图搜文比文本特征列。

详细的推导、结果与讨论见 `report/main.pdf`（正文 4 页）。

## 结果

十个精选案例全部命中，图像与文本特征都在 `rtol=5e-4`、`atol=5e-5` 内与教师 FP32
参考一致。用 `a panda` 检索，熊猫图以 0.713 排第一；把该图作为查询做图搜文，它的原始
caption 以 0.812 排第一。

## 说明与限制

- 仓库只带十张演示图，检索分数只表示在这十张候选里的相对匹配程度，不是数据集准确率；
- 训练工程与完整数据集不在此仓库，模型为课程提供的微调权重；
- 图片与 caption 版权归原出处（The New York Times），仅用于课程演示。
