"""
Single-file LightRAG + knowledge graph Streamlit app for Assignment 3.

Install dependencies:
    pip install streamlit lightrag-hku requests pandas numpy networkx

Pull Ollama models:
    ollama pull nomic-embed-text
    ollama pull llama3
    ollama pull mistral

Run the app:
    streamlit run streamlit_rag_app.py

Optional environment variables:
    OLLAMA_BASE_URL=http://localhost:11434
    NEWS_CSV_PATH=data/news_articles.csv
    LIGHTRAG_WORKING_DIR=data/lightrag_storage
"""

import asyncio
import hashlib
import itertools
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import networkx as nx
import numpy as np
import pandas as pd
import requests
import streamlit as st
from qdrant_client import QdrantClient
from qdrant_client.http import models

try:
    from lightrag import LightRAG, QueryParam
    from lightrag.llm.ollama import ollama_embed, ollama_model_complete
    from lightrag.utils import wrap_embedding_func_with_attrs

    LIGHTRAG_AVAILABLE = True
except ImportError:
    LightRAG = QueryParam = None
    ollama_embed = ollama_model_complete = None
    wrap_embedding_func_with_attrs = None
    LIGHTRAG_AVAILABLE = False


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "assignment3_news_rag")
ENTITY_MIN_ARTICLES = int(os.getenv("GRAPH_ENTITY_MIN_ARTICLES", "1"))
DEFAULT_ARTICLE_LIMIT = int(os.getenv("DEFAULT_ARTICLE_LIMIT", "10"))
DEFAULT_LIGHTRAG_LIMIT = int(os.getenv("DEFAULT_LIGHTRAG_LIMIT", "5"))
LIGHTRAG_MAX_ARTICLE_CHARS = int(os.getenv("LIGHTRAG_MAX_ARTICLE_CHARS", "1800"))
LIGHTRAG_EMBEDDING_MODEL = os.getenv("LIGHTRAG_EMBEDDING_MODEL", "nomic-embed-text")
LIGHTRAG_INDEX_VERSION = os.getenv("LIGHTRAG_INDEX_VERSION", "fast_v2")
APP_DIR = Path(__file__).resolve().parent


def resolve_app_path(path_value: str | None, default_relative_path: str) -> str:
    """Resolve relative config paths from this file, not the launch directory."""
    path = Path(path_value or default_relative_path).expanduser()
    if not path.is_absolute():
        path = APP_DIR / path
    return str(path.resolve())


NEWS_CSV_PATH = resolve_app_path(os.getenv("NEWS_CSV_PATH"), "data/news_articles.csv")
LIGHTRAG_WORKING_DIR = resolve_app_path(os.getenv("LIGHTRAG_WORKING_DIR"), "data/lightrag_storage")


if LIGHTRAG_AVAILABLE:
    @wrap_embedding_func_with_attrs(embedding_dim=768, max_token_size=8192, model_name=LIGHTRAG_EMBEDDING_MODEL)
    async def lightrag_ollama_embedding(texts: list[str]) -> np.ndarray:
        return await ollama_embed.func(texts, embed_model=LIGHTRAG_EMBEDDING_MODEL, host=OLLAMA_BASE_URL)
else:
    lightrag_ollama_embedding = None


STOP_ENTITIES = {
    "A", "An", "And", "Are", "As", "At", "BBC", "But", "By", "For", "From", "GMT", "He", "Her", "His",
    "I", "If", "In", "It", "Its", "May", "Mr", "Ms", "No", "Not", "Of", "On", "Or", "She", "So", "That",
    "The", "Their", "There", "They", "This", "To", "US", "Was", "We", "What", "When", "Where", "Who",
    "Why", "With", "You",
}


@dataclass
class RetrievedDoc:
    text: str
    score: float
    metadata: dict


def clean_text(text: str) -> str:
    """Normalize whitespace while keeping article content intact."""
    return re.sub(r"\s+", " ", str(text)).strip()


def fixed_chunking(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Simple fixed-size word chunks with overlap."""
    words = clean_text(text).split()
    if not words:
        return []

    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        if len(chunk.split()) >= 25 or not chunks:
            chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks


def recursive_chunking(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Recursive splitter inspired by LangChain's RecursiveCharacterTextSplitter."""
    text = clean_text(text)
    separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " "]

    def split_recursive(segment: str, sep_index: int = 0) -> list[str]:
        if len(segment.split()) <= chunk_size or sep_index >= len(separators):
            return fixed_chunking(segment, chunk_size, overlap)

        separator = separators[sep_index]
        pieces = [piece.strip() for piece in segment.split(separator) if piece.strip()]
        if len(pieces) == 1:
            return split_recursive(segment, sep_index + 1)

        chunks = []
        current = ""
        for piece in pieces:
            candidate = f"{current}{separator}{piece}".strip() if current else piece
            if len(candidate.split()) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.extend(split_recursive(current, sep_index + 1))
                current = piece
        if current:
            chunks.extend(split_recursive(current, sep_index + 1))
        return chunks

    raw_chunks = split_recursive(text)
    if overlap <= 0 or len(raw_chunks) <= 1:
        return raw_chunks

    overlapped = []
    for i, chunk in enumerate(raw_chunks):
        if i == 0:
            overlapped.append(chunk)
            continue
        previous_tail = " ".join(raw_chunks[i - 1].split()[-overlap:])
        overlapped.append(f"{previous_tail} {chunk}".strip())
    return overlapped


@st.cache_data(show_spinner=False)
def cached_embed_text(text: str, model_name: str) -> list[float]:
    """Cache Ollama embeddings by text and embedding model."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": model_name, "prompt": text},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embedding"]


def embed_text(text: str, model_name: str) -> list[float]:
    """Embed text with a local Ollama embedding model."""
    return cached_embed_text(clean_text(text), model_name)


def semantic_chunking(text: str, chunk_size: int, overlap: int, embedding_model: str) -> list[str]:
    """Group neighboring sentences until semantic similarity drops or chunks get large."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text(text)) if s.strip()]
    if len(sentences) <= 1:
        return fixed_chunking(text, chunk_size, overlap)

    embeddings = [np.array(embed_text(sentence, embedding_model)) for sentence in sentences]
    chunks = []
    current_sentences = [sentences[0]]
    current_embedding = embeddings[0]
    similarity_threshold = 0.58

    for sentence, sentence_embedding in zip(sentences[1:], embeddings[1:]):
        current_words = " ".join(current_sentences).split()
        denom = np.linalg.norm(current_embedding) * np.linalg.norm(sentence_embedding)
        similarity = float(np.dot(current_embedding, sentence_embedding) / denom) if denom else 0.0

        if len(current_words) >= chunk_size or (len(current_words) >= 60 and similarity < similarity_threshold):
            chunks.append(" ".join(current_sentences))
            tail = " ".join(chunks[-1].split()[-overlap:]) if overlap else ""
            current_sentences = [tail, sentence] if tail else [sentence]
            current_embedding = sentence_embedding
        else:
            current_sentences.append(sentence)
            current_embedding = (current_embedding + sentence_embedding) / 2

    if current_sentences:
        chunks.append(" ".join(s for s in current_sentences if s))
    return chunks


def chunk_text(text: str, strategy: str, chunk_size: int, embedding_model: str) -> list[str]:
    """Dispatch to the selected chunking strategy."""
    overlap = max(0, min(chunk_size // 4, 80))
    if strategy == "Fixed-size chunking":
        return fixed_chunking(text, chunk_size, overlap)
    if strategy == "Recursive chunking":
        return recursive_chunking(text, chunk_size, overlap)
    if strategy == "Semantic chunking":
        return semantic_chunking(text, chunk_size, overlap, embedding_model)
    raise ValueError(f"Unknown chunking strategy: {strategy}")


def generate_with_ollama(prompt: str, model_name: str, temperature: float = 0.1) -> str:
    """Generate text with a local Ollama chat/generation model."""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=180,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def collection_exists(client: QdrantClient, collection_name: str) -> bool:
    try:
        return client.collection_exists(collection_name)
    except Exception:
        collections = client.get_collections().collections
        return any(collection.name == collection_name for collection in collections)


def ensure_collection(client: QdrantClient, collection_name: str, vector_size: int, recreate: bool = False) -> None:
    """Create the Qdrant collection when missing or when settings changed."""
    if recreate and collection_exists(client, collection_name):
        client.delete_collection(collection_name)

    if not collection_exists(client, collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        )


def stable_point_id(text: str, metadata: dict) -> int:
    """Qdrant accepts integer IDs; hash metadata and text into a stable positive int."""
    raw = f"{metadata.get('source_id', '')}|{metadata.get('chunk_index', '')}|{text}"
    return int(hashlib.md5(raw.encode("utf-8")).hexdigest()[:15], 16)


def upsert_chunks_to_qdrant(
    chunks: list[dict],
    collection_name: str,
    embedding_model: str,
    recreate_collection: bool,
) -> int:
    """Embed chunks and store vectors plus metadata in Qdrant."""
    if not chunks:
        return 0

    first_embedding = embed_text(chunks[0]["text"], embedding_model)
    client = get_qdrant_client()
    ensure_collection(client, collection_name, len(first_embedding), recreate=recreate_collection)

    points = []
    for chunk in chunks:
        embedding = first_embedding if chunk is chunks[0] else embed_text(chunk["text"], embedding_model)
        metadata = chunk["metadata"]
        points.append(
            models.PointStruct(
                id=stable_point_id(chunk["text"], metadata),
                vector=embedding,
                payload={
                    "text": chunk["text"],
                    **metadata,
                    "embedding_model": embedding_model,
                },
            )
        )

    client.upsert(collection_name=collection_name, points=points)
    return len(points)


def qdrant_search(client: QdrantClient, collection_name: str, query_vector: list[float], top_k: int):
    """Compatibility wrapper for different qdrant-client versions."""
    try:
        result = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        return result.points
    except AttributeError:
        return client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
        )


def retrieve_docs(query: str, collection_name: str, embedding_model: str, top_k: int) -> list[RetrievedDoc]:
    """Standard similarity search: embed query, search Qdrant, return top chunks."""
    client = get_qdrant_client()
    query_embedding = embed_text(query, embedding_model)
    hits = qdrant_search(client, collection_name, query_embedding, top_k)

    docs = []
    for hit in hits:
        payload = hit.payload or {}
        docs.append(
            RetrievedDoc(
                text=payload.get("text", ""),
                score=float(hit.score),
                metadata={key: value for key, value in payload.items() if key != "text"},
            )
        )
    return docs


def format_context(docs: Iterable[RetrievedDoc]) -> str:
    """Format retrieved chunks with passage IDs and titles for grounded citation."""
    blocks = []
    for i, doc in enumerate(docs, start=1):
        passage_id = doc.metadata.get("chunk_id", f"passage_{i}")
        title = doc.metadata.get("title", "Untitled source")
        blocks.append(
            f"Passage ID: {passage_id}\n"
            f"Source article title: {title}\n"
            f"Similarity score: {doc.score:.4f}\n"
            f"Text: {doc.text}"
        )
    return "\n\n---\n\n".join(blocks)


def build_answer_prompt(query: str, docs: list[RetrievedDoc]) -> str:
    """Grounded prompt: answer only from provided passages and cite passage IDs/titles."""
    return f"""
You are a careful news RAG assistant.

Rules:
1. Answer only from the provided passages.
2. If the passages do not answer the question, say the information is missing.
3. Cite every factual claim inline using [passage_id | source article title].
4. Do not use outside knowledge.

Question:
{query}

Provided passages:
{format_context(docs)}

Answer:
""".strip()


def extract_entities(text: str, max_entities: int = 30) -> list[str]:
    """Extract simple named entities without requiring a separate NLP model."""
    cleaned = clean_text(text)
    candidates = re.findall(
        r"\b(?:[A-Z][a-zA-Z0-9&'-]+|[A-Z]{2,})(?:\s+(?:[A-Z][a-zA-Z0-9&'-]+|[A-Z]{2,}))*",
        cleaned,
    )
    entities = []
    seen = set()
    for candidate in candidates:
        entity = candidate.strip(" .,'\"()[]{}")
        entity = re.sub(r"\s+", " ", entity)
        if not entity or entity in STOP_ENTITIES or len(entity) < 3:
            continue
        if entity.split()[0] in STOP_ENTITIES:
            continue
        key = entity.lower()
        if key not in seen:
            entities.append(entity)
            seen.add(key)
        if len(entities) >= max_entities:
            break
    return entities


def query_terms(query: str) -> set[str]:
    """Lowercase content words for lexical matching."""
    stopwords = {
        "about", "after", "again", "against", "also", "and", "answer", "are", "article", "between",
        "did", "does", "for", "from", "get", "has", "have", "how", "into", "news", "that", "the",
        "their", "there", "this", "was", "were", "what", "when", "where", "which", "while", "with",
    }
    return {term for term in re.findall(r"[a-zA-Z0-9]{3,}", query.lower()) if term not in stopwords}


@st.cache_data(show_spinner=False)
def build_news_knowledge_graph(limit: int) -> dict:
    """Build an article/entity co-occurrence graph from the scraped news CSV."""
    df = load_predefined_news(limit)
    graph = nx.Graph()
    entity_to_articles: dict[str, set[str]] = {}
    article_entities: dict[str, list[str]] = {}

    for row_index, row in df.iterrows():
        article_id = str(row.get("article_id", f"doc_{row_index:04d}"))
        title = str(row.get("title", "Untitled"))
        source = str(row.get("source", "Unknown source"))
        text = " ".join(
            str(row.get(part, ""))
            for part in ("title", "source", "summary", "text")
            if pd.notna(row.get(part, ""))
        )
        entities = extract_entities(text, max_entities=24)
        article_entities[article_id] = entities
        graph.add_node(article_id, label=title[:80], kind="article", source=source)

        for entity in entities:
            graph.add_node(entity, label=entity, kind="entity")
            graph.add_edge(article_id, entity, weight=1, relation="mentions")
            entity_to_articles.setdefault(entity.lower(), set()).add(article_id)

        for left, right in itertools.combinations(entities[:14], 2):
            if graph.has_edge(left, right):
                graph[left][right]["weight"] += 1
            else:
                graph.add_edge(left, right, weight=1, relation="co-occurs")

    low_signal_entities = [
        entity
        for entity, articles in entity_to_articles.items()
        if len(articles) < ENTITY_MIN_ARTICLES and len(entity.split()) == 1
    ]
    for entity_key in low_signal_entities:
        entity = next((node for node in graph.nodes if str(node).lower() == entity_key), None)
        if entity and graph.has_node(entity):
            graph.remove_node(entity)
        entity_to_articles.pop(entity_key, None)

    return {
        "df": df,
        "graph": graph,
        "entity_to_articles": {key: sorted(value) for key, value in entity_to_articles.items()},
        "article_entities": article_entities,
    }


def article_snippet(row: pd.Series, terms: set[str], max_chars: int = 1300) -> str:
    """Prefer sentences that overlap the question terms."""
    text = clean_text(str(row.get("text", "")))
    sentences = re.split(r"(?<=[.!?])\s+", text)
    selected = []
    for sentence in sentences:
        lower_sentence = sentence.lower()
        if terms and any(term in lower_sentence for term in terms):
            selected.append(sentence)
        if len(" ".join(selected)) >= max_chars:
            break
    if not selected:
        selected = sentences[:4]
    snippet = clean_text(" ".join(selected))
    return snippet[:max_chars].rsplit(" ", 1)[0] if len(snippet) > max_chars else snippet


def graph_to_dot(graph: nx.Graph, focus_nodes: list[str], max_neighbors: int = 28) -> str:
    """Create a small Graphviz DOT graph for Streamlit."""
    nodes = []
    for node in focus_nodes:
        if graph.has_node(node):
            nodes.append(node)
            ranked_neighbors = sorted(
                graph.neighbors(node),
                key=lambda neighbor: graph[node][neighbor].get("weight", 1),
                reverse=True,
            )
            nodes.extend(ranked_neighbors[:max_neighbors])

    nodes = list(dict.fromkeys(nodes))[:max_neighbors]
    subgraph = graph.subgraph(nodes)
    lines = ["graph G {", "  graph [layout=neato, overlap=false, splines=true];", "  node [fontname=Arial];"]
    for node, attrs in subgraph.nodes(data=True):
        label = str(attrs.get("label", node)).replace('"', "'")
        kind = attrs.get("kind")
        shape = "box" if kind == "article" else "ellipse"
        fill = "#fff2cc" if kind == "article" else "#d9ead3"
        lines.append(f'  "{node}" [label="{label}", shape={shape}, style=filled, fillcolor="{fill}"];')
    for left, right, attrs in subgraph.edges(data=True):
        weight = attrs.get("weight", 1)
        penwidth = min(5, 1 + float(weight) / 2)
        lines.append(f'  "{left}" -- "{right}" [penwidth={penwidth:.1f}, color="#777777"];')
    lines.append("}")
    return "\n".join(lines)


def graph_overview_dot(graph: nx.Graph, max_nodes: int = 32) -> str:
    """Create an overview graph from the highest-degree entity/article nodes."""
    if graph.number_of_nodes() == 0:
        return ""

    ranked_nodes = sorted(graph.degree, key=lambda item: item[1], reverse=True)
    focus_nodes = [node for node, _ in ranked_nodes[: max(1, max_nodes // 3)]]
    return graph_to_dot(graph, focus_nodes, max_neighbors=max_nodes)


def retrieve_graph_docs(query: str, limit: int, top_k: int) -> tuple[list[RetrievedDoc], dict]:
    """GraphRAG retrieval from article/entity links and co-occurrence expansion."""
    graph_state = build_news_knowledge_graph(limit)
    df = graph_state["df"]
    graph = graph_state["graph"]
    entity_to_articles = graph_state["entity_to_articles"]
    terms = query_terms(query)
    query_entity_names = extract_entities(query, max_entities=12)
    query_entity_keys = {entity.lower().rstrip("'s") for entity in query_entity_names}
    matched_entities = [
        entity for entity in graph.nodes
        for entity_terms in [query_terms(str(entity))]
        if graph.nodes[entity].get("kind") == "entity" and (
            str(entity).lower().rstrip("'s") in query_entity_keys
            or str(entity).lower() in terms
            or (len(str(entity).split()) > 1 and entity_terms and entity_terms.issubset(terms))
        )
    ]

    article_scores: dict[str, float] = {}
    expanded_entities = set(matched_entities)
    for entity in matched_entities:
        for neighbor in graph.neighbors(entity):
            if graph.nodes[neighbor].get("kind") == "entity":
                expanded_entities.add(neighbor)

    for entity in expanded_entities:
        article_ids = entity_to_articles.get(str(entity).lower(), [])
        for article_id in article_ids:
            score = 4.0 if entity in matched_entities else 0.35
            article_scores[article_id] = article_scores.get(article_id, 0.0) + score

    for _, row in df.iterrows():
        article_id = str(row.get("article_id", ""))
        searchable = clean_text(
            " ".join(str(row.get(part, "")) for part in ("title", "source", "summary", "text"))
        ).lower()
        title_summary = clean_text(" ".join(str(row.get(part, "")) for part in ("title", "summary"))).lower()
        overlap = sum(1 for term in terms if term in searchable)
        title_summary_overlap = sum(1 for term in terms if term in title_summary)
        if overlap:
            article_scores[article_id] = article_scores.get(article_id, 0.0) + overlap + (4 * title_summary_overlap)

    ranked_article_ids = sorted(article_scores, key=article_scores.get, reverse=True)[:top_k]
    docs = []
    for rank, article_id in enumerate(ranked_article_ids, start=1):
        row = df[df["article_id"].astype(str) == article_id].iloc[0]
        entities = graph_state["article_entities"].get(article_id, [])
        docs.append(
            RetrievedDoc(
                text=article_snippet(row, terms),
                score=float(article_scores[article_id]),
                metadata={
                    "chunk_id": f"{article_id}_graph_{rank:02d}",
                    "source_id": article_id,
                    "chunk_index": rank,
                    "title": str(row.get("title", "Untitled")),
                    "source": str(row.get("source", "Unknown source")),
                    "url": str(row.get("url", "")),
                    "chunking_strategy": "GraphRAG article/entity retrieval",
                    "graph_entities": entities[:12],
                },
            )
        )

    focus_nodes = matched_entities[:6] + ranked_article_ids[:6]
    debug = {
        "query_entities": query_entity_names,
        "matched_graph_entities": matched_entities[:12],
        "expanded_graph_entities": list(expanded_entities)[:20],
        "ranked_articles": ranked_article_ids,
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
        "dot": graph_to_dot(graph, focus_nodes) if focus_nodes else "",
    }
    return docs, debug


def build_graphrag_prompt(query: str, docs: list[RetrievedDoc], graph_debug: dict) -> str:
    """Prompt the model to use retrieved passages plus graph signals."""
    graph_entities = ", ".join(graph_debug.get("matched_graph_entities", [])[:12]) or "None"
    expanded_entities = ", ".join(graph_debug.get("expanded_graph_entities", [])[:18]) or "None"
    return f"""
You are a careful GraphRAG news assistant.

Use the passages as evidence and the graph entities as relationship hints.
Rules:
1. Answer only from the provided passages.
2. Explain important relationships when the graph shows connected entities.
3. If the passages do not answer the question, say the information is missing.
4. Cite every factual claim inline using [passage_id | source article title].
5. Do not use outside knowledge.

Question:
{query}

Matched graph entities:
{graph_entities}

Expanded related entities:
{expanded_entities}

Provided passages:
{format_context(docs)}

Answer:
""".strip()


def run_standard_rag(query: str, collection_name: str, embedding_model: str, llm_model: str, top_k: int):
    """Standard RAG: query embedding -> similarity search -> grounded answer."""
    docs = retrieve_docs(query, collection_name, embedding_model, top_k)
    answer = generate_with_ollama(build_answer_prompt(query, docs), llm_model)
    return answer, docs


def run_hyde(query: str, collection_name: str, embedding_model: str, llm_model: str, top_k: int):
    """HyDE: generate a hypothetical answer, embed it, then retrieve using that richer text."""
    hyde_prompt = f"""
Write a short hypothetical news answer that could answer this question.
Do not cite sources. This is only used to improve retrieval.

Question: {query}
Hypothetical answer:
""".strip()
    hypothetical_answer = generate_with_ollama(hyde_prompt, llm_model)
    docs = retrieve_docs(hypothetical_answer, collection_name, embedding_model, top_k)
    answer = generate_with_ollama(build_answer_prompt(query, docs), llm_model)
    return answer, docs, hypothetical_answer


def run_flare(query: str, collection_name: str, embedding_model: str, llm_model: str, top_k: int):
    """Simplified FLARE: draft an answer, retrieve again from the draft, then revise with more context."""
    initial_docs = retrieve_docs(query, collection_name, embedding_model, max(1, top_k // 2))
    draft_prompt = build_answer_prompt(query, initial_docs) + "\n\nWrite a brief draft answer."
    draft_answer = generate_with_ollama(draft_prompt, llm_model)

    follow_up_query = f"{query}\n\nDraft answer needing verification:\n{draft_answer}"
    expanded_docs = retrieve_docs(follow_up_query, collection_name, embedding_model, top_k)
    final_prompt = build_answer_prompt(query, expanded_docs) + "\n\nRevise the draft using only these passages."
    final_answer = generate_with_ollama(final_prompt, llm_model)
    return final_answer, expanded_docs, draft_answer


def run_graphrag(
    query: str,
    collection_name: str,
    embedding_model: str,
    llm_model: str,
    top_k: int,
    article_limit: int,
    include_vector_search: bool = False,
):
    """GraphRAG: combine vector hits with an entity/article knowledge graph expansion."""
    graph_docs, graph_debug = retrieve_graph_docs(query, article_limit, top_k)
    vector_docs = []
    if include_vector_search:
        try:
            vector_docs = retrieve_docs(query, collection_name, embedding_model, max(2, top_k // 2))
        except Exception as exc:
            graph_debug["vector_retrieval_warning"] = f"{type(exc).__name__}: {exc}"

    seen = set()
    combined_docs = []
    for doc in graph_docs + vector_docs:
        key = (doc.metadata.get("source_id"), doc.text[:120])
        if key in seen:
            continue
        seen.add(key)
        combined_docs.append(doc)
        if len(combined_docs) >= max(top_k, 4):
            break

    answer = generate_with_ollama(build_graphrag_prompt(query, combined_docs, graph_debug), llm_model)
    return answer, combined_docs, graph_debug


def run_rag_pipeline(
    query: str,
    retrieval_strategy: str,
    collection_name: str,
    embedding_model: str,
    llm_model: str,
    top_k: int,
    article_limit: int | None = None,
) -> dict:
    """Run the selected retrieval strategy and return answer, chunks, and debug info."""
    start = time.perf_counter()
    debug = {"strategy": retrieval_strategy}

    if retrieval_strategy == "Standard similarity search":
        answer, docs = run_standard_rag(query, collection_name, embedding_model, llm_model, top_k)
    elif retrieval_strategy == "HyDE (Hypothetical Document Embeddings)":
        answer, docs, hypothetical_answer = run_hyde(query, collection_name, embedding_model, llm_model, top_k)
        debug["hypothetical_answer"] = hypothetical_answer
    elif retrieval_strategy == "FLARE (Forward-Looking Active Retrieval)":
        answer, docs, draft_answer = run_flare(query, collection_name, embedding_model, llm_model, top_k)
        debug["draft_answer"] = draft_answer
    elif retrieval_strategy == "GraphRAG knowledge graph":
        answer, docs, graph_debug = run_graphrag(
            query=query,
            collection_name=collection_name,
            embedding_model=embedding_model,
            llm_model=llm_model,
            top_k=top_k,
            article_limit=article_limit or get_predefined_news_count(),
            include_vector_search=False,
        )
        debug.update(graph_debug)
    else:
        raise ValueError(f"Unknown retrieval strategy: {retrieval_strategy}")

    debug["time_seconds"] = round(time.perf_counter() - start, 3)
    debug["top_k"] = top_k
    debug["embedding_model"] = embedding_model
    debug["llm_model"] = llm_model
    debug["collection_name"] = collection_name
    return {"answer": answer, "docs": docs, "debug": debug}


def load_predefined_news(limit: int) -> pd.DataFrame:
    """Load scraped Assignment 3 news data when available."""
    if not os.path.exists(NEWS_CSV_PATH):
        return pd.DataFrame(columns=["article_id", "title", "source", "text"])
    df = pd.read_csv(NEWS_CSV_PATH)
    df = df.dropna(subset=["text"]).head(limit).copy()
    return df


def safe_name(value: str) -> str:
    """Make a stable filesystem-safe name."""
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("_") or "default"


def lightrag_workspace_dir(llm_model: str, article_limit: int) -> str:
    """Use a ready workspace if present, otherwise return the preferred workspace path."""
    preferred = os.path.join(
        LIGHTRAG_WORKING_DIR,
        f"{safe_name(llm_model)}_{article_limit}_articles_{safe_name(LIGHTRAG_INDEX_VERSION)}",
    )
    legacy = os.path.join(LIGHTRAG_WORKING_DIR, f"{safe_name(llm_model)}_{article_limit}_articles")
    candidates = [preferred, legacy]

    if os.path.isdir(LIGHTRAG_WORKING_DIR):
        prefix = f"{safe_name(llm_model)}_{article_limit}_articles"
        for entry in os.scandir(LIGHTRAG_WORKING_DIR):
            if entry.is_dir() and entry.name.startswith(prefix) and entry.path not in candidates:
                candidates.append(entry.path)

    return next((candidate for candidate in candidates if lightrag_index_ready(candidate)), preferred)


def focused_lightrag_workspace_dir(llm_model: str, query: str, docs: list[RetrievedDoc]) -> str:
    """Workspace for a small query-focused LightRAG index."""
    doc_ids = "_".join(str(doc.metadata.get("source_id", "")) for doc in docs)
    digest = hashlib.md5(f"{llm_model}|{query}|{doc_ids}|{LIGHTRAG_INDEX_VERSION}".encode("utf-8")).hexdigest()[:12]
    return os.path.join(LIGHTRAG_WORKING_DIR, "focused", f"{safe_name(llm_model)}_{digest}")


def format_article_for_lightrag(row: pd.Series) -> str:
    """Format one scraped article for LightRAG ingestion."""
    article_text = clean_text(str(row.get("text", "")))
    if len(article_text) > LIGHTRAG_MAX_ARTICLE_CHARS:
        article_text = article_text[:LIGHTRAG_MAX_ARTICLE_CHARS].rsplit(" ", 1)[0]
    return "\n".join(
        [
            f"Article ID: {row.get('article_id', '')}",
            f"Title: {row.get('title', '')}",
            f"Source: {row.get('source', '')}",
            f"Published: {row.get('published', '')}",
            f"URL: {row.get('url', '')}",
            f"Summary: {row.get('summary', '')}",
            "",
            article_text,
        ]
    )


def format_retrieved_doc_for_lightrag(doc: RetrievedDoc) -> str:
    """Format a graph-matched article snippet for query-focused LightRAG ingestion."""
    return "\n".join(
        [
            f"Article ID: {doc.metadata.get('source_id', '')}",
            f"Title: {doc.metadata.get('title', '')}",
            f"Source: {doc.metadata.get('source', '')}",
            f"URL: {doc.metadata.get('url', '')}",
            "",
            clean_text(doc.text),
        ]
    )


def lightrag_index_ready(working_dir: str) -> bool:
    """Check that LightRAG has the graph, chunk store, and vector stores needed for retrieval."""
    if not os.path.isdir(working_dir):
        return False
    required_files = [
        "graph_chunk_entity_relation.graphml",
        "kv_store_text_chunks.json",
        "vdb_chunks.json",
        "vdb_entities.json",
        "vdb_relationships.json",
    ]
    return all(os.path.getsize(os.path.join(working_dir, file)) > 2 for file in required_files if os.path.exists(os.path.join(working_dir, file))) and all(
        os.path.exists(os.path.join(working_dir, file)) for file in required_files
    )


def reset_lightrag_workspace(working_dir: str) -> None:
    """Remove an incomplete LightRAG workspace, constrained to the configured storage root."""
    root = os.path.abspath(LIGHTRAG_WORKING_DIR)
    target = os.path.abspath(working_dir)
    if os.path.isdir(target) and os.path.commonpath([root, target]) == root:
        try:
            shutil.rmtree(target)
        except PermissionError:
            pass


async def create_lightrag(llm_model: str, working_dir: str) -> LightRAG:
    """Create and initialize a LightRAG instance backed by Ollama."""
    if not LIGHTRAG_AVAILABLE:
        raise RuntimeError("LightRAG is not installed. Run: pip install lightrag-hku")
    os.makedirs(working_dir, exist_ok=True)
    rag = LightRAG(
        working_dir=working_dir,
        llm_model_func=ollama_model_complete,
        llm_model_name=llm_model,
        embedding_func=lightrag_ollama_embedding,
        llm_model_kwargs={"host": OLLAMA_BASE_URL, "options": {"num_ctx": 8192}},
        chunk_token_size=500,
        chunk_overlap_token_size=50,
        entity_extract_max_gleaning=0,
        max_extract_input_tokens=4096,
        summary_max_tokens=300,
        summary_context_size=3000,
        max_parallel_insert=1,
        llm_model_max_async=1,
        embedding_func_max_async=1,
        embedding_batch_num=4,
    )
    await rag.initialize_storages()
    return rag


async def build_lightrag_index_async(article_limit: int, llm_model: str) -> dict:
    """Index a small scraped-news subset into LightRAG."""
    working_dir = lightrag_workspace_dir(llm_model, article_limit)
    if os.path.isdir(working_dir) and not lightrag_index_ready(working_dir):
        reset_lightrag_workspace(working_dir)
    df = load_predefined_news(article_limit)
    if df.empty:
        raise RuntimeError(f"No scraped news articles found at {NEWS_CSV_PATH}")

    rag = await create_lightrag(llm_model, working_dir)
    try:
        documents = [format_article_for_lightrag(row) for _, row in df.iterrows()]
        ids = [str(row.get("article_id", f"news_{i:04d}")) for i, (_, row) in enumerate(df.iterrows())]
        file_paths = [str(row.get("url", "")) or str(row.get("title", "")) for _, row in df.iterrows()]
        await rag.ainsert(documents, ids=ids, file_paths=file_paths)
    finally:
        await rag.finalize_storages()

    return {"articles": len(df), "working_dir": working_dir}


async def query_lightrag_async(query: str, article_limit: int, llm_model: str, mode: str, top_k: int) -> str:
    """Query an existing LightRAG index."""
    working_dir = lightrag_workspace_dir(llm_model, article_limit)
    if not lightrag_index_ready(working_dir):
        await build_lightrag_index_async(article_limit, llm_model)

    rag = await create_lightrag(llm_model, working_dir)
    try:
        return await rag.aquery(
            query,
            param=QueryParam(
                mode=mode,
                top_k=top_k,
                chunk_top_k=top_k,
                include_references=True,
                response_type="Concise news answer with citations",
            ),
        )
    finally:
        await rag.finalize_storages()


async def build_focused_lightrag_index_async(query: str, docs: list[RetrievedDoc], llm_model: str) -> str:
    """Build a small LightRAG index from graph-selected evidence for one query."""
    working_dir = focused_lightrag_workspace_dir(llm_model, query, docs)
    if os.path.isdir(working_dir) and not lightrag_index_ready(working_dir):
        reset_lightrag_workspace(working_dir)

    if not lightrag_index_ready(working_dir):
        rag = await create_lightrag(llm_model, working_dir)
        try:
            documents = [format_retrieved_doc_for_lightrag(doc) for doc in docs]
            ids = [str(doc.metadata.get("source_id", f"doc_{i:04d}")) for i, doc in enumerate(docs)]
            file_paths = [str(doc.metadata.get("url", "")) or str(doc.metadata.get("title", "")) for doc in docs]
            await rag.ainsert(documents, ids=ids, file_paths=file_paths)
        finally:
            await rag.finalize_storages()

    return working_dir


async def query_focused_lightrag_async(
    query: str,
    docs: list[RetrievedDoc],
    llm_model: str,
    mode: str,
    top_k: int,
) -> tuple[str, str]:
    """Query a LightRAG index built only from graph-selected articles."""
    if not docs:
        raise RuntimeError("No graph-selected articles were available for LightRAG.")

    working_dir = await build_focused_lightrag_index_async(query, docs, llm_model)
    rag = await create_lightrag(llm_model, working_dir)
    try:
        answer = await rag.aquery(
            query,
            param=QueryParam(
                mode=mode,
                top_k=max(top_k, len(docs)),
                chunk_top_k=max(top_k, len(docs)),
                include_references=True,
                response_type="Concise news answer with citations",
            ),
        )
    finally:
        await rag.finalize_storages()
    return answer, working_dir


def build_lightrag_index(article_limit: int, llm_model: str) -> dict:
    return asyncio.run(build_lightrag_index_async(article_limit, llm_model))


def query_lightrag(query: str, article_limit: int, llm_model: str, mode: str, top_k: int) -> str:
    return asyncio.run(query_lightrag_async(query, article_limit, llm_model, mode, top_k))


def query_focused_lightrag(
    query: str,
    docs: list[RetrievedDoc],
    llm_model: str,
    mode: str,
    top_k: int,
) -> tuple[str, str]:
    return asyncio.run(query_focused_lightrag_async(query, docs, llm_model, mode, top_k))


def answer_with_graph_fallback(query: str, article_limit: int, llm_model: str, top_k: int) -> tuple[str, list[RetrievedDoc], dict]:
    """Answer from the visible knowledge graph when LightRAG cannot retrieve context."""
    graph_docs, graph_debug = retrieve_graph_docs(query, article_limit, top_k)
    answer = generate_with_ollama(build_graphrag_prompt(query, graph_docs, graph_debug), llm_model)
    graph_debug["fallback_used"] = True
    return answer, graph_docs, graph_debug


@st.cache_data(show_spinner=False)
def get_predefined_news_count() -> int:
    """Count available scraped articles for the indexing slider."""
    if not os.path.exists(NEWS_CSV_PATH):
        return 5
    return int(pd.read_csv(NEWS_CSV_PATH, usecols=["text"]).dropna().shape[0])


def get_ready_lightrag_article_limits(llm_model: str) -> list[int]:
    """Find article limits that already have a complete LightRAG index."""
    if not os.path.isdir(LIGHTRAG_WORKING_DIR):
        return []

    limits = set()
    pattern = re.compile(rf"^{re.escape(safe_name(llm_model))}_(\d+)_articles(?:_|$)")
    for entry in os.scandir(LIGHTRAG_WORKING_DIR):
        if not entry.is_dir():
            continue
        match = pattern.match(entry.name)
        if match and lightrag_index_ready(entry.path):
            limits.add(int(match.group(1)))
    return sorted(limits)


def build_chunks_from_dataframe(df: pd.DataFrame, chunking_strategy: str, chunk_size: int, embedding_model: str) -> list[dict]:
    """Turn loaded documents into chunk records ready for Qdrant."""
    records = []
    for row_index, row in df.iterrows():
        source_id = str(row.get("article_id", f"doc_{row_index:04d}"))
        title = str(row.get("title", f"Document {row_index + 1}"))
        source = str(row.get("source", "uploaded/predefined"))
        url = str(row.get("url", ""))
        text = str(row.get("text", ""))
        chunks = chunk_text(text, chunking_strategy, chunk_size, embedding_model)

        for chunk_index, chunk in enumerate(chunks):
            records.append(
                {
                    "text": chunk,
                    "metadata": {
                        "chunk_id": f"{source_id}_chunk_{chunk_index:03d}",
                        "source_id": source_id,
                        "chunk_index": chunk_index,
                        "title": title,
                        "source": source,
                        "url": url,
                        "chunking_strategy": chunking_strategy,
                    },
                }
            )
    return records


def build_chunks_from_upload(uploaded_file, chunking_strategy: str, chunk_size: int, embedding_model: str) -> list[dict]:
    """Load a user-uploaded text file and chunk it."""
    if uploaded_file is None:
        return []
    text = uploaded_file.read().decode("utf-8", errors="ignore")
    chunks = chunk_text(text, chunking_strategy, chunk_size, embedding_model)
    return [
        {
            "text": chunk,
            "metadata": {
                "chunk_id": f"upload_chunk_{i:03d}",
                "source_id": uploaded_file.name,
                "chunk_index": i,
                "title": uploaded_file.name,
                "source": "uploaded text file",
                "url": "",
                "chunking_strategy": chunking_strategy,
            },
        }
        for i, chunk in enumerate(chunks)
    ]


def show_connection_help() -> None:
    st.info(
        "This app expects Ollama at http://localhost:11434 and Qdrant at http://localhost:6333. "
        "You can override these with OLLAMA_BASE_URL and QDRANT_URL environment variables."
    )


def main() -> None:
    st.set_page_config(page_title="News GraphRAG Chatbot", layout="wide")
    st.title("News GraphRAG Chatbot")
    st.caption("Ask questions over scraped news using a visible entity knowledge graph.")

    with st.sidebar:
        st.header("Configuration")
        llm_model = st.selectbox("LLM Model (Ollama)", ["llama3", "mistral"])
        lightrag_mode = st.selectbox("LightRAG query mode", ["naive", "mix", "hybrid", "local", "global"])
        top_k = st.slider("LightRAG top-k", min_value=1, max_value=10, value=4, step=1)
        available_articles = max(5, get_predefined_news_count())
        ready_article_limits = get_ready_lightrag_article_limits(llm_model)
        default_article_limit = ready_article_limits[0] if ready_article_limits else min(available_articles, max(5, DEFAULT_ARTICLE_LIMIT))
        article_limit = st.slider(
            "Scraped news articles",
            min_value=5,
            max_value=available_articles,
            value=default_article_limit,
            step=5,
            help="Keep this small because LightRAG indexing uses the local LLM to extract entities and relations.",
        )
        use_focused_lightrag = st.checkbox(
            "Build query-focused LightRAG index",
            value=False,
            help="Slower: creates a new LightRAG index from graph-selected articles for each question.",
        )
        st.caption(f"Fast mode trims each article to about {LIGHTRAG_MAX_ARTICLE_CHARS:,} characters before indexing.")
        if ready_article_limits:
            st.caption(f"Ready LightRAG article counts for {llm_model}: {', '.join(map(str, ready_article_limits))}.")

    working_dir = lightrag_workspace_dir(llm_model, article_limit)
    st.info(
        "This version uses the official LightRAG package for indexing/querying, plus a visible graph preview "
        "for the scraped news corpus."
    )

    st.subheader("LightRAG Index")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        build_index = st.button("Build LightRAG Index", type="primary", disabled=not LIGHTRAG_AVAILABLE)
    with col_b:
        if LIGHTRAG_AVAILABLE:
            if lightrag_index_ready(working_dir):
                st.success(f"Ready: `{working_dir}`")
            else:
                st.warning("No LightRAG index yet. Build it before asking a question.")
        else:
            st.error("LightRAG is not installed. Run `pip install lightrag-hku`.")

    if build_index:
        try:
            with st.spinner("LightRAG is extracting entities, relations, and chunks from the scraped news..."):
                index_info = build_lightrag_index(article_limit, llm_model)
            st.success(f"Indexed {index_info['articles']} articles with LightRAG.")
        except Exception as exc:
            st.error(f"LightRAG indexing failed: {type(exc).__name__}: {exc}")

    st.subheader("Knowledge Graph Preview")
    try:
        with st.spinner("Building the visible knowledge graph from scraped news..."):
            graph_state = build_news_knowledge_graph(article_limit)
            graph = graph_state["graph"]
        col_1, col_2, col_3 = st.columns(3)
        col_1.metric("Graph nodes", graph.number_of_nodes())
        col_2.metric("Graph edges", graph.number_of_edges())
        col_3.metric("Articles graphed", len(graph_state["df"]))
        overview_dot = graph_overview_dot(graph)
        if overview_dot:
            st.graphviz_chart(overview_dot)
        else:
            st.info("No graph nodes were created from the selected scraped news articles.")
    except Exception as exc:
        st.error(f"Knowledge graph preview failed: {type(exc).__name__}: {exc}")

    st.subheader("Query")
    query = st.text_area("User query", value="What did OpenAI announce about Codex on phones?", height=90)
    run_query = st.button("Run Query", type="primary")

    if run_query:
        if not query.strip():
            st.warning("Enter a query first.")
            return

        try:
            spinner_text = (
                "Selecting graph evidence, building a focused LightRAG context, then querying..."
                if use_focused_lightrag
                else "Selecting graph evidence, then querying the ready LightRAG index..."
            )
            with st.spinner(spinner_text):
                graph_docs, graph_debug = retrieve_graph_docs(query, article_limit, top_k)
                if use_focused_lightrag:
                    answer, answer_working_dir = query_focused_lightrag(
                        query=query,
                        docs=graph_docs,
                        llm_model=llm_model,
                        mode=lightrag_mode,
                        top_k=top_k,
                    )
                else:
                    if not lightrag_index_ready(working_dir):
                        raise RuntimeError(
                            f"No ready LightRAG index at {working_dir}. "
                            "Choose a ready article count in the sidebar or click Build LightRAG Index."
                        )
                    answer = query_lightrag(
                        query=query,
                        article_limit=article_limit,
                        llm_model=llm_model,
                        mode=lightrag_mode,
                        top_k=top_k,
                    )
                    answer_working_dir = working_dir
                used_graph_fallback = False
                if "[no-context]" in answer.lower() or "not able to provide an answer" in answer.lower():
                    answer, graph_docs, graph_debug = answer_with_graph_fallback(
                        query=query,
                        article_limit=article_limit,
                        llm_model=llm_model,
                        top_k=top_k,
                    )
                    used_graph_fallback = True

            st.subheader("LightRAG Answer")
            if used_graph_fallback:
                st.warning("LightRAG did not retrieve context, so the app answered from the visible knowledge graph evidence.")
            else:
                index_kind = "focused index" if use_focused_lightrag else "ready index"
                st.success(f"LightRAG retrieved context from {index_kind}: `{answer_working_dir}`")
            st.write(answer)

            st.subheader("Query-Focused Knowledge Graph")
            col_1, col_2, col_3 = st.columns(3)
            col_1.metric("Graph nodes", graph_debug.get("graph_nodes", 0))
            col_2.metric("Graph edges", graph_debug.get("graph_edges", 0))
            col_3.metric("Ranked articles", len(graph_debug.get("ranked_articles", [])))
            dot = graph_debug.get("dot", "")
            if dot:
                st.graphviz_chart(dot)
            with st.expander("Graph retrieval details"):
                st.write("Matched entities")
                st.write(graph_debug.get("matched_graph_entities", []))
                st.write("Expanded related entities")
                st.write(graph_debug.get("expanded_graph_entities", []))
                st.write("Ranked article IDs")
                st.write(graph_debug.get("ranked_articles", []))

            st.subheader("Graph-Matched Article Evidence")
            for i, doc in enumerate(graph_docs, start=1):
                title = doc.metadata.get("title", "Untitled source")
                chunk_id = doc.metadata.get("chunk_id", f"chunk_{i}")
                with st.expander(f"{i}. {chunk_id} | score={doc.score:.4f} | {title}"):
                    st.write(doc.text)
                    st.json(doc.metadata)
        except Exception as exc:
            st.error(f"LightRAG query failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
