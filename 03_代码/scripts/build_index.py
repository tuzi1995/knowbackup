#!/usr/bin/env python3
"""
构建混合检索索引：
  - 语义向量索引（FAISS，支持本地模型或 API embedding）
  - 关键词索引（jieba 分词 + BM25，含自定义产品词典）
"""

import hashlib
import json
import os
import pickle
import shutil
import sys
import tempfile
import numpy as np
import jieba
from rank_bm25 import BM25Okapi

# 将 src 目录加入导入路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from paths import INDEX_DIR, PARSED_CONVERSATIONS_PATH, RUNTIME_DIR

# ---------- 配置 ----------
LOCAL_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
BATCH_SIZE = 64

# 自定义分词词典：型号、部件名、错误码、业务术语
CUSTOM_WORDS = [
    # 产品型号
    "G20S Ultra", "G20S", "P20 Pro", "P20 Ultra", "P20", "A30 Pro", "A30",
    "G10", "G10S", "G20", "T8", "T7", "Q Revo", "S8", "S7",
    "Z1 Plus", "Z1", "M1", "H50 Ultra", "H50",
    "A20", "A10", "Q5", "Q8", "V20", "P10",
    # 洗地机/洗衣机型号
    "A30 Pro Combo", "A30 Combo", "F25", "F10",
    # 部件/功能
    "激光雷达", "激光头", "激光测距", "LDS", "回充", "回充座", "充电桩",
    "滚刷", "主刷", "边刷", "拖布", "滤网", "尘盒", "水箱",
    "基站", "自清洁", "热风烘干", "自动集尘", "上下水",
    "旋转轴", "主轮", "万向轮", "弹片", "充电触片",
    "悬崖传感器", "沿墙传感器", "碰撞传感器", "ToF",
    "内筒", "底脚", "运输螺杆", "脱水", "烘干",
    # 错误/状态
    "错误1", "错误2", "错误3", "错误4", "错误5", "错误6", "错误7", "错误8",
    "错误9", "错误10", "错误61", "报错", "异响", "噪音", "震动",
    # 业务
    "延保", "保修卡", "序列号", "SN码", "以旧换新", "开箱扫码",
    "退换货", "补发", "备件", "上门维修", "寄修", "工单",
]


def load_custom_dict():
    """加载自定义分词词典"""
    for word in CUSTOM_WORDS:
        jieba.add_word(word, freq=10000)


CHECKPOINT_VERSION = 1
EMBEDDING_TEXT_VERSION = 1


def _embedding_text(item):
    """Build the exact text sent to the embedding model for one conversation."""
    text = item["problem_text"]
    if item["models"]:
        text += "\n型号: " + " ".join(item["models"])
    if item["error_codes"]:
        text += "\n错误码: " + " ".join(item["error_codes"])
    media_summary = item.get("media_summary") or {}
    if media_summary.get("has_agent_media"):
        hints = []
        if media_summary.get("agent_img"):
            hints.append(f"{media_summary['agent_img']}张操作示意图")
        if media_summary.get("agent_video"):
            hints.append(f"{media_summary['agent_video']}个操作演示视频")
        if hints:
            text += "\n客服提供了" + "、".join(hints)
    return text


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path, value):
    directory = os.path.dirname(path)
    fd, temporary_path = tempfile.mkstemp(prefix=".checkpoint-", dir=directory)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as target:
            json.dump(value, target, ensure_ascii=False)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def _prepare_api_checkpoint(parsed_path, api_config, total, checkpoint_root):
    configured_dimensions = int(api_config.get("embedding_dimensions") or 0)
    source_hash = _sha256_file(parsed_path)
    identity = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "embedding_text_version": EMBEDDING_TEXT_VERSION,
        "source_sha256": source_hash,
        "api_url_sha256": hashlib.sha256(
            str(api_config.get("embedding_api_url", "")).rstrip("/").encode("utf-8")
        ).hexdigest(),
        "model": api_config.get("embedding_model", ""),
        "configured_dimensions": configured_dimensions,
        "total": total,
    }
    signature = hashlib.sha256(
        json.dumps(identity, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    checkpoint_path = os.path.join(checkpoint_root, signature)
    vector_path = os.path.join(checkpoint_path, "vectors.npy")
    manifest_path = os.path.join(checkpoint_path, "manifest.json")
    os.makedirs(checkpoint_root, mode=0o700, exist_ok=True)
    os.chmod(checkpoint_root, 0o700)

    completed = 0
    dimensions = 0
    valid_checkpoint = False
    if os.path.isfile(manifest_path) and os.path.isfile(vector_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as source:
                manifest = json.load(source)
            dimensions = int(manifest["dimensions"])
            completed = int(manifest["completed_count"])
            vectors = np.load(vector_path, mmap_mode="r")
            valid_checkpoint = (
                manifest.get("identity") == identity
                and manifest.get("checkpoint_version") == CHECKPOINT_VERSION
                and vectors.dtype == np.float32
                and vectors.shape == (total, dimensions)
                and 0 < dimensions
                and 0 <= completed <= total
                and (not configured_dimensions or dimensions == configured_dimensions)
            )
            del vectors
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            valid_checkpoint = False

    if not valid_checkpoint:
        if os.path.isdir(checkpoint_path):
            shutil.rmtree(checkpoint_path)
        os.makedirs(checkpoint_path, mode=0o700)
        completed = 0
        dimensions = configured_dimensions
    else:
        os.chmod(checkpoint_path, 0o700)
        os.chmod(vector_path, 0o600)

    return {
        "identity": identity,
        "path": checkpoint_path,
        "vector_path": vector_path,
        "manifest_path": manifest_path,
        "completed": completed,
        "dimensions": dimensions,
        "configured_dimensions": configured_dimensions,
    }


def _build_api_vectors(data, api_config, parsed_path, checkpoint_root, log):
    from api_client import call_embeddings

    checkpoint = _prepare_api_checkpoint(
        parsed_path, api_config, len(data), checkpoint_root
    )
    total = len(data)
    completed = checkpoint["completed"]
    dimensions = checkpoint["dimensions"]
    vector_path = checkpoint["vector_path"]

    if completed:
        log(f"从断点恢复向量: {completed}/{total}",
            25 + int(65 * completed / total))
        vectors = np.load(vector_path, mmap_mode="r+")
    elif dimensions:
        vectors = np.lib.format.open_memmap(
            vector_path, mode="w+", dtype=np.float32, shape=(total, dimensions)
        )
        os.chmod(vector_path, 0o600)
    else:
        vectors = None

    for start in range(completed, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        texts = [_embedding_text(item) for item in data[start:end]]
        batch_vectors = call_embeddings(texts, batch_size=BATCH_SIZE)
        batch_array = np.asarray(batch_vectors, dtype=np.float32)
        if batch_array.ndim != 2 or batch_array.shape[0] != end - start:
            raise ValueError(
                f"Embedding 返回数量异常: 期望 {end - start} 条，"
                f"实际 {batch_array.shape[0] if batch_array.ndim else 0} 条"
            )
        if dimensions and batch_array.shape[1] != dimensions:
            raise ValueError(
                f"Embedding 维度异常: 配置/检查点为 {dimensions}，"
                f"本批返回 {batch_array.shape[1]}"
            )
        if not dimensions:
            dimensions = int(batch_array.shape[1])
            vectors = np.lib.format.open_memmap(
                vector_path, mode="w+", dtype=np.float32,
                shape=(total, dimensions),
            )
            os.chmod(vector_path, 0o600)
        if batch_array.shape[1] != dimensions:
            raise ValueError(
                f"Embedding 维度异常: 期望 {dimensions}，实际 {batch_array.shape[1]}"
            )
        if not np.isfinite(batch_array).all():
            raise ValueError("Embedding 返回了非有限数值，已停止写入检查点")

        vectors[start:end] = batch_array
        vectors.flush()
        completed = end
        _atomic_write_json(checkpoint["manifest_path"], {
            "checkpoint_version": CHECKPOINT_VERSION,
            "identity": checkpoint["identity"],
            "dimensions": dimensions,
            "completed_count": completed,
        })
        del texts, batch_vectors, batch_array

        batch_num = (end + BATCH_SIZE - 1) // BATCH_SIZE
        total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
        if batch_num % 5 == 0 or end == total:
            pct = 25 + int(65 * batch_num / total_batches)
            log(f"  向量化进度: {end}/{total}", pct)

    if vectors is not None:
        vectors.flush()
        del vectors
    return vector_path, dimensions, checkpoint["path"]


def build_index(parsed_path: str, progress_cb=None, index_dir=None, checkpoint_dir=None):
    index_dir = index_dir or INDEX_DIR
    checkpoint_dir = checkpoint_dir or os.path.join(
        RUNTIME_DIR, "human_embedding_checkpoints"
    )

    def log(msg, pct=None):
        try:
            print(msg)
        except (OSError, BrokenPipeError):
            pass
        if progress_cb:
            progress_cb(msg, pct)

    os.makedirs(index_dir, exist_ok=True)
    load_custom_dict()

    log(f"加载解析数据: {parsed_path}", 5)
    with open(parsed_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    log(f"  共 {len(data)} 条", 10)
    if not data:
        raise ValueError("没有符合检索质量规则的会话，未构建索引")

    # ---------- 构建 BM25 关键词索引 ----------
    log("\n构建 BM25 关键词索引（含自定义词典）...", 15)
    tokenized_corpus = [
        list(jieba.cut(item["problem_text"] + "\n" + item["solution_text"]))
        for item in data
    ]
    bm25 = BM25Okapi(tokenized_corpus)
    del tokenized_corpus
    log("  BM25 索引完成", 20)

    # ---------- 语义向量索引 ----------
    api_checkpoint_path = None
    use_api = False
    try:
        from api_config import is_api_configured, load_config
        if is_api_configured():
            use_api = True
    except ImportError:
        pass

    if use_api:
        from api_config import load_config as load_api_config
        api_cfg = load_api_config()
        log(f"\n使用 API Embedding: {api_cfg['embedding_model']}", 25)
        vector_path, dim, api_checkpoint_path = _build_api_vectors(
            data, api_cfg, parsed_path, checkpoint_dir, log
        )
        model_name = api_cfg["embedding_model"]

        import faiss
        index = faiss.IndexFlatIP(dim)
        vectors = np.load(vector_path, mmap_mode="r")
        index_batch_size = BATCH_SIZE * 16
        for start in range(0, len(data), index_batch_size):
            end = min(start + index_batch_size, len(data))
            batch = np.array(vectors[start:end], dtype=np.float32, copy=True)
            norms = np.linalg.norm(batch, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            batch /= norms
            index.add(batch)
            del batch, norms
        del vectors
        log(f"  向量矩阵: ({len(data)}, {dim})", 90)
    else:
        log(f"\n使用本地模型: {LOCAL_MODEL_NAME}", 25)
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(LOCAL_MODEL_NAME)
        dim = model.get_sentence_embedding_dimension()
        log(f"  模型加载完成，向量维度: {dim}", 30)

        log("生成向量嵌入...", 35)
        texts_for_embedding = [_embedding_text(item) for item in data]
        embeddings = model.encode(
            texts_for_embedding,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        del texts_for_embedding
        model_name = LOCAL_MODEL_NAME
        log(f"  向量矩阵: {embeddings.shape}", 90)

        import faiss
        index = faiss.IndexFlatIP(dim)
        for start in range(0, len(embeddings), BATCH_SIZE * 16):
            index.add(np.asarray(embeddings[start:start + BATCH_SIZE * 16], dtype=np.float32))
        del embeddings

    log(f"  FAISS 索引完成，共 {index.ntotal} 条向量", 93)

    # ---------- 保存 ----------
    log("保存索引文件...", 95)
    faiss_path = os.path.join(index_dir, "faiss.index")
    bm25_path = os.path.join(index_dir, "bm25.pkl")
    data_path = os.path.join(index_dir, "data.json")
    model_path = os.path.join(index_dir, "model_info.json")

    faiss.write_index(index, faiss_path)
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    with open(model_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_name": model_name,
            "dim": dim,
            "use_api": use_api,
        }, f, ensure_ascii=False)

    log(f"索引保存完成！共 {len(data)} 条", 100)
    # The import pipeline removes this only after the new index is validated
    # and atomically published. On any earlier failure it remains resumable.
    return api_checkpoint_path


if __name__ == "__main__":
    parsed = sys.argv[1] if len(sys.argv) > 1 else PARSED_CONVERSATIONS_PATH
    build_index(parsed)
