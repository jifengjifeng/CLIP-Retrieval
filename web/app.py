"""图文检索网页（项目五）：把前四个项目接成一个能用的搜索应用。

- 图像编码器与文本编码器来自 project4-multimodal-student（纯 NumPy 前向）；
- 图库把图片、英文描述和两组 512 维向量存在一起（JSON + npz）；
- FastAPI 负责查询、排序和页面，Uvicorn 负责起服务；
- 分数图用 Matplotlib 现场画，突出得分最高的一行。

运行：
    python -m uvicorn app:app --host 127.0.0.1 --port 8765

首次启动会在 storage/ 下编码十张演示图并缓存特征，约 7 秒；之后直接读缓存。
"""

import io
import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# 路径：app.py 在 web/ 下，模型代码默认在 ../model/（单独运行时回退到 ../p4/...）。
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
# 模型代码默认在仓库的 ../model；在这里单独运行时回退到 ../p4/project4-multimodal-student。
DEFAULT_MODEL = ROOT.parent / "model"
LEGACY_MODEL = ROOT.parent / "p4" / "project4-multimodal-student"
P4 = Path(os.environ.get("MODEL_DIR") or (DEFAULT_MODEL if DEFAULT_MODEL.exists() else LEGACY_MODEL))
STORAGE = ROOT / "storage"
UPLOADS = STORAGE / "uploads"
TEMPLATES = ROOT / "templates"
STATIC = ROOT / "static"

sys.path.insert(0, str(P4))
from clip import CLIP  # noqa: E402  （必须先加好 sys.path 再导入）

STORAGE.mkdir(exist_ok=True)
UPLOADS.mkdir(exist_ok=True)

print("正在加载 OpenCLIP 权重……", flush=True)
model = CLIP(P4 / "openclip.npz")

# Windows 上 Matplotlib 默认字体没有中文，这里显式指定雅黑/黑体，缺了就退回默认。
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 图库：一条记录 = 一张图 + 它的英文描述 + 两个特征向量。
# ---------------------------------------------------------------------------
def image_path(record):
    """把记录里的相对路径还原成磁盘路径（演示图在 P4，上传图在 p5/storage）。"""
    if record["source"] == "demo":
        return P4 / record["image"]
    return STORAGE / record["image"]


def image_url(record):
    """给前端用的 URL：/media/demo/xxx.jpg 或 /media/upload/xxx.jpg。"""
    return "/media/" + record["image"].replace("demo_data/images/", "demo/").replace("uploads/", "upload/")


def build_gallery():
    """第一次运行时编码十张演示图；之后从 storage 直接读缓存。"""
    feature_file = STORAGE / "features.npz"
    record_file = STORAGE / "gallery.json"
    if feature_file.exists() and record_file.exists():
        records = json.loads(record_file.read_text(encoding="utf-8"))
        with np.load(feature_file) as data:
            return records, data["image_features"], data["text_features"]

    demo = json.loads((P4 / "demo_data/cases.json").read_text(encoding="utf-8"))
    records = []
    image_features, text_features = [], []
    for row in demo["gallery"]:
        record = {
            "id": len(records),
            "article_id": row["article_id"],
            "image": "demo_data/" + row["image"],
            "caption": row["caption"],
            "headline": row["headline"],
            "url": row["url"],
            "source": "demo",
        }
        records.append(record)
        image_features.append(model.encode_image(image_path(record))[0])
        text_features.append(model.encode_text(row["text"])[0])

    image_features = np.stack(image_features).astype("float32")
    text_features = np.stack(text_features).astype("float32")
    np.savez(feature_file, image_features=image_features, text_features=text_features)
    record_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records, image_features, text_features


records, image_features, text_features = build_gallery()
print(f"图库就绪：{len(records)} 张图片，{len(records)} 条描述", flush=True)


# ---------------------------------------------------------------------------
# 查询缓存：一次搜索要算两次（返回结果 + 画分数图），按查询键缓存一份。
# ---------------------------------------------------------------------------
query_cache = {}


def text_vector(query):
    key = ("text", query)
    if key not in query_cache:
        query_cache[key] = model.encode_text([query])[0]
    return query_cache[key]


def image_vector(image_id):
    key = ("image", image_id)
    if key not in query_cache:
        if image_id.startswith("demo:"):
            # 直接用图库里的某张图当查询，方便演示图搜文。
            article_id = image_id[5:]
            record = next((row for row in records if row["article_id"] == article_id), None)
            if record is None:
                raise HTTPException(404, "图库里没有这张图片")
            path = image_path(record)
        else:
            path = UPLOADS / f"{image_id}.jpg"
            if not path.exists():
                raise HTTPException(404, "找不到这张上传的图片")
        query_cache[key] = model.encode_image(path)[0]
    return query_cache[key]


def score_rows(mode, value):
    """返回图库每一行的得分：文搜图比图像特征，图搜文比文本特征。"""
    if mode == "text":
        vector = text_vector(value)
        return model.similarity(image_features, vector[None])[:, 0]
    vector = image_vector(value)
    return model.similarity(vector[None], text_features)[0]


# ---------------------------------------------------------------------------
# FastAPI 应用
# ---------------------------------------------------------------------------
class SearchRequest(BaseModel):
    mode: str
    query: str | None = None
    image_id: str | None = None
    top_k: int = 5


app = FastAPI(title="NumPy CLIP 图文检索")

app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    return (TEMPLATES / "index.html").read_text(encoding="utf-8")


@app.get("/media/demo/{name}")
def media_demo(name: str):
    path = P4 / "demo_data" / "images" / name
    return file_or_404(path)


@app.get("/media/upload/{name}")
def media_upload(name: str):
    return file_or_404(UPLOADS / name)


def file_or_404(path: Path):
    if not path.is_file():
        raise HTTPException(404, "文件不存在")
    return FileResponse(path)


@app.post("/api/search")
def search(request: SearchRequest):
    """返回排序后的结果；分数是余弦相似度，只表示相对匹配程度。"""
    started = time.perf_counter()
    mode, value = resolve_query(request)
    scores = score_rows(mode, value)
    order = model.rank(scores)[: max(1, min(request.top_k, 10))]

    results = []
    for position, index in enumerate(order, 1):
        row = records[int(index)]
        results.append({
            "rank": position,
            "score": round(float(scores[index]), 4),
            "image": image_url(row),
            "caption": row["caption"],
            "headline": row["headline"],
            "url": row["url"],
            "source": row["source"],
        })

    elapsed = round((time.perf_counter() - started) * 1000)
    return {
        "mode": mode,
        "query": request.query if mode == "text" else None,
        "image_id": request.image_id if mode == "image" else None,
        "elapsed_ms": elapsed,
        "results": results,
    }


def resolve_query(request):
    """把请求整理成 (mode, 查询值)，并做最基本的参数检查。"""
    mode = request.mode
    if mode == "text":
        query = (request.query or "").strip()
        if not query:
            raise HTTPException(400, "请输入一句英文描述")
        return mode, query
    if mode == "image":
        if not request.image_id:
            raise HTTPException(400, "请先上传一张图片")
        return mode, request.image_id
    raise HTTPException(400, "未知的检索方向")


@app.post("/api/upload")
async def upload(image: UploadFile = File(...)):
    """接收一张图片查询，存成临时文件，返回它的编号和访问地址。"""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(400, "只支持图片文件")
    image_id = uuid.uuid4().hex[:12]
    path = UPLOADS / f"{image_id}.jpg"
    with path.open("wb") as handle:
        shutil.copyfileobj(image.file, handle)
    try:
        with Image.open(path) as picture:
            picture = picture.convert("RGB")
            width, height = picture.size
            picture.save(path, quality=92)
    except Exception:
        path.unlink(missing_ok=True)
        raise HTTPException(400, "图片无法读取，请换一张")
    return {"image_id": image_id, "url": f"/media/upload/{path.name}", "width": width, "height": height}


@app.get("/api/examples")
def examples():
    """给“上传图片”面板提供几张图库示例，省得用户去找本地文件。"""
    # 固定挑四张有代表性的：熊猫、鸟群、老爷车、美术馆。
    picks = [records[index] for index in (0, 1, 3, 7)]
    return [
        {"article_id": row["article_id"], "image": image_url(row), "caption": row["caption"]}
        for row in picks
    ]


@app.get("/api/chart.png")
def chart(mode: str, query: str | None = None, image_id: str | None = None, top_k: int = 5):
    """按图库行号画柱状图：每行一根柱，得分最高的那根用橙色标出。"""
    request = SearchRequest(mode=mode, query=query, image_id=image_id, top_k=top_k)
    mode, value = resolve_query(request)
    scores = score_rows(mode, value)
    best = int(np.argmax(scores))

    figure, axes = plt.subplots(figsize=(7.6, 2.9), dpi=150)
    colors = ["#f59e0b" if index == best else "#cbd5e1" for index in range(len(scores))]
    axes.bar(range(len(scores)), scores, color=colors, width=0.62)
    axes.set_xticks(range(len(scores)))
    axes.set_xticklabels([f"{index + 1:02d}" for index in range(len(scores))], fontsize=8)
    axes.set_xlabel("图库行号（01–10）", fontsize=9)
    axes.set_ylabel("余弦相似度", fontsize=9)
    axes.set_ylim(min(0.0, float(scores.min()) - 0.05), max(1.0, float(scores.max()) + 0.05))
    axes.spines[["top", "right"]].set_visible(False)
    axes.tick_params(axis="y", labelsize=8)
    figure.tight_layout()

    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", transparent=False, facecolor="white")
    plt.close(figure)
    buffer.seek(0)
    return Response(buffer.getvalue(), media_type="image/png")
