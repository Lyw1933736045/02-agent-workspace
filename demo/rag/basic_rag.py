"""
简易 RAG Demo

流程：
1. 读取本地文档
2. 按段落分块
3. 创建嵌入向量
4. 存入 ChromaDB 向量数据库
5. 用户查询 -> 检索相关文档 -> 拼接 prompt -> 生成回答

模式（由 LLM_PROVIDER 控制）：
  ollama   - 全本地：nomic-embed-text 检索 + qwen2.5:7b 回答（默认）
  deepseek - 云端：本地 MiniLM 检索 + DeepSeek 回答

Ollama 模式环境变量（可选）：
  OLLAMA_BASE_URL      默认 http://localhost:11434/v1
  OLLAMA_CHAT_MODEL    默认 qwen2.5:7b
  OLLAMA_EMBED_MODEL   默认 nomic-embed-text
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")
load_dotenv(Path(__file__).resolve().parents[2] / "hello_agent" / ".env")


def configure_no_proxy() -> None:
    """本地 Ollama 请求强制不走系统代理，避免 502"""
    local_hosts = "localhost,127.0.0.1,::1"
    existing = os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or ""
    merged = ",".join(dict.fromkeys(filter(None, [h.strip() for h in f"{existing},{local_hosts}".split(",")])))
    os.environ["NO_PROXY"] = merged
    os.environ["no_proxy"] = merged

    if os.getenv("LLM_PROVIDER", "ollama").lower() == "ollama":
        for key in (
            "http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
            "all_proxy", "ALL_PROXY",
        ):
            os.environ.pop(key, None)


configure_no_proxy()

import chromadb
import httpx
from chromadb.errors import NotFoundError
from chromadb.utils.embedding_functions import (
    OpenAIEmbeddingFunction,
    SentenceTransformerEmbeddingFunction,
)
from openai import OpenAI

DOC_PATH = Path(__file__).parent / "sample_docs.txt"
CHROMA_PATH = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "basic_rag_demo"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()

# Ollama 本地配置
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "qwen2.5:7b")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

# DeepSeek / 云端配置
API_KEY = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "")
API_BASE = os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_API_BASE", "https://api.deepseek.com")
CHAT_MODEL = os.getenv("LLM_MODEL_ID") or os.getenv("CHAT_MODEL", "deepseek-chat")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "")
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY", "")
EMBEDDING_API_BASE = os.getenv("EMBEDDING_API_BASE") or os.getenv("OPENAI_API_BASE", "")


def load_document(path: Path) -> str:
    """读取本地文档"""
    return path.read_text(encoding="utf-8")


def split_into_chunks(text: str) -> list[str]:
    """按段落分块（空行分隔）"""
    chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
    return chunks


def ensure_ollama_model(model_name: str) -> None:
    """检查 Ollama 模型是否已下载"""
    if LLM_PROVIDER != "ollama":
        return

    client = httpx.Client(trust_env=False, timeout=10.0)
    try:
        response = client.get(f"{OLLAMA_BASE_URL.rstrip('/v1')}/api/tags")
        response.raise_for_status()
        installed = {m["name"] for m in response.json().get("models", [])}
        installed |= {name.split(":")[0] for name in installed}
        if model_name not in installed and f"{model_name}:latest" not in installed:
            raise ValueError(
                f'Ollama 模型 "{model_name}" 未安装，请先执行：ollama pull {model_name}'
            )
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"无法连接 Ollama（{OLLAMA_BASE_URL}），请确认 Ollama 已启动。"
        ) from exc
    finally:
        client.close()


def create_embedding_function():
    """创建嵌入函数"""
    if LLM_PROVIDER == "ollama":
        ensure_ollama_model(OLLAMA_EMBED_MODEL)
        print(f"  使用 Ollama embedding: {OLLAMA_EMBED_MODEL}")
        return OpenAIEmbeddingFunction(
            api_key="ollama",
            api_base=OLLAMA_BASE_URL,
            model_name=OLLAMA_EMBED_MODEL,
        )

    if EMBEDDING_MODEL and EMBEDDING_API_KEY and EMBEDDING_API_BASE:
        print(f"  使用远程 embedding: {EMBEDDING_MODEL}")
        return OpenAIEmbeddingFunction(
            api_key=EMBEDDING_API_KEY,
            api_base=EMBEDDING_API_BASE,
            model_name=EMBEDDING_MODEL,
        )

    print("  使用本地 embedding: all-MiniLM-L6-v2")
    return SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


def create_llm_client() -> OpenAI:
    if LLM_PROVIDER == "ollama":
        ensure_ollama_model(OLLAMA_CHAT_MODEL)
        return OpenAI(
            api_key="ollama",
            base_url=OLLAMA_BASE_URL,
            http_client=httpx.Client(trust_env=False),
        )
    return OpenAI(api_key=API_KEY, base_url=API_BASE)


def get_chat_model() -> str:
    if LLM_PROVIDER == "ollama":
        return OLLAMA_CHAT_MODEL
    return CHAT_MODEL


def build_vector_store(chunks: list[str]) -> chromadb.Collection:
    """将文档分块存入 ChromaDB 向量数据库"""
    embedding_fn = create_embedding_function()
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # 重建集合，避免重复运行 demo 时数据叠加
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except (ValueError, NotFoundError):
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    ids = [f"chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": DOC_PATH.name, "chunk_index": i}
        for i in range(len(chunks))
    ]
    collection.add(
        documents=chunks,
        ids=ids,
        metadatas=metadatas,
    )
    print(f"[向量库] 成功存入 {len(chunks)} 个文档分块")
    return collection


def retrieve_relevant_docs(
    collection: chromadb.Collection,
    query: str,
    top_k: int = 3,
) -> list[dict]:
    """
    根据用户查询检索相关文档

    Args:
        collection: ChromaDB 集合
        query: 用户查询文本
        top_k: 返回最相关的文档数量

    Returns:
        检索结果列表，每项包含文档内容、距离和元数据
    """
    results = collection.query(
        query_texts=[query],
        n_results=top_k,
    )

    retrieved = []
    for i in range(len(results["documents"][0])):
        retrieved.append(
            {
                "content": results["documents"][0][i],
                "distance": results["distances"][0][i],
                "metadata": results["metadatas"][0][i],
            }
        )
    return retrieved


def generate_answer(query: str, retrieved_docs: list[dict]) -> str:
    """
    基于检索到的文档生成回答

    Args:
        query: 用户问题
        retrieved_docs: 检索到的相关文档列表

    Returns:
        LLM 生成的回答文本
    """
    context_parts = []
    for i, doc in enumerate(retrieved_docs, start=1):
        context_parts.append(f"[参考文档 {i}]\n{doc['content']}")
    context = "\n\n".join(context_parts)

    system_prompt = (
        "你是一个知识问答助手。请基于提供的参考文档回答用户问题。"
        "如果文档中没有相关信息，请明确说明。"
    )
    user_prompt = f"""参考文档：
{context}

用户问题：{query}

请基于上述参考文档回答问题。"""

    client = create_llm_client()
    response = client.chat.completions.create(
        model=get_chat_model(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response.choices[0].message.content or ""


def ask(query: str, collection: chromadb.Collection, top_k: int = 3) -> str:
    """完整的 RAG 问答流程"""
    print(f"\n[查询] {query}")
    retrieved = retrieve_relevant_docs(collection, query, top_k=top_k)
    print(f"[检索] 找到 {len(retrieved)} 条相关文档")
    for i, doc in enumerate(retrieved, start=1):
        print(f"  - 文档 {i} (distance={doc['distance']:.4f})")

    answer = generate_answer(query, retrieved)
    print(f"[回答] {answer}")
    return answer


def main() -> None:
    if LLM_PROVIDER != "ollama" and not API_KEY:
        raise ValueError("请设置 LLM_API_KEY 或 OPENAI_API_KEY，或使用 LLM_PROVIDER=ollama")

    print(f"[配置] 模式: {LLM_PROVIDER}")
    print(f"[配置] 对话模型: {get_chat_model()}")
    if LLM_PROVIDER == "ollama":
        print(f"[配置] Ollama 地址: {OLLAMA_BASE_URL}")
    else:
        print(f"[配置] API 地址: {API_BASE}")

    print("[1/5] 读取本地文档...")
    text = load_document(DOC_PATH)

    print("[2/5] 按段落分块...")
    chunks = split_into_chunks(text)
    print(f"  共 {len(chunks)} 个分块")

    print("[3/5] 创建嵌入向量...")
    print("[4/5] 存入 ChromaDB...")
    collection = build_vector_store(chunks)

    print("[5/5] 开始问答演示...")
    ask("什么是 RAG？", collection)
    ask("ChromaDB 有什么作用？", collection)
    ask("MCP 是什么？", collection)


if __name__ == "__main__":
    main()
