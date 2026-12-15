# News GraphRAG Chatbot: Grounded Q&A over Scraped News

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![LightRAG](https://img.shields.io/badge/LightRAG-GraphRAG-6A5ACD)
![Ollama](https://img.shields.io/badge/Ollama-Llama_3_%7C_Mistral-000000?logo=ollama&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-vector_DB-DC244C)
![Scrapy](https://img.shields.io/badge/Scrapy-crawler-60A839)
![DeepEval](https://img.shields.io/badge/DeepEval-faithfulness-4B8BBE)

A retrieval-augmented generation (RAG) system that answers questions about current
news **using only evidence it retrieved, with inline citations**. It covers the
whole pipeline: a Scrapy crawler collects recent articles from 23 news feeds, the
articles are chunked and embedded, and a Streamlit chatbot answers questions with
either vector RAG or **GraphRAG**, which pulls in related articles through an entity
knowledge graph you can see in the app. Guardrails block prompt injection, and
faithfulness is measured with DeepEval.

Everything runs locally on open-source models through Ollama, so no paid API keys
are needed.

> UChicago MS in Applied Data Science · Natural Language Processing · Built by **Janvi Gandhi**

![App overview: LightRAG index and knowledge graph preview](assets/app_overview.png)

## Highlights

- **Raised faithfulness from 0.80 to 0.90** (DeepEval, 5 hand-written gold
  questions) by adding wider retrieval, hybrid reranking, and an answer-evidence
  check
- **477 articles from 23 news feeds** (BBC, NPR, AP, Guardian, TechCrunch, and more)
  scraped with Scrapy, deduplicated, and split into **2,653 overlapping chunks**
- **GraphRAG with a visible knowledge graph:** a 10-article index already yields
  230 entity nodes and 1,143 relationships. Each answer shows the query-focused
  subgraph and the ranked evidence behind it
- **Guardrails:** prompt-injection blocking, a low-retrieval-confidence refusal,
  and an output check that every claim cites a retrieved passage

## How it works

```mermaid
flowchart LR
    A[RSS feeds<br/>BBC · NPR · AP · Guardian · TechCrunch] -->|Scrapy| B[(news_articles.csv<br/>477 articles)]
    B --> C[Chunking<br/>fixed / recursive / semantic]
    C --> D[Embeddings<br/>MiniLM · nomic-embed-text]
    D --> E[(Qdrant<br/>vector store)]
    B --> F[Entity extraction]
    F --> G[(Knowledge graph<br/>LightRAG + NetworkX)]
    Q[User question] --> H{Guardrails}
    H -->|blocked| X[Refusal]
    H -->|ok| R[Retrieve: vector top-k<br/>or graph expansion]
    E --> R
    G --> R
    R --> K[Rerank + evidence selection]
    K --> L[LLM via Ollama<br/>Llama 3 / Mistral]
    L --> M[Cited answer<br/>+ evidence + subgraph]
    M --> N[DeepEval<br/>faithfulness]
```

1. **Scrape:** `scrapy_news_spider.py` reads 27 RSS feeds, follows each link,
   cleans the article body, and keeps articles with at least 120 words.
2. **Chunk and embed:** 220-word chunks with 50-word overlap, embedded with
   `all-MiniLM-L6-v2` (384-dim) in the notebook and Ollama embeddings in the app.
3. **Retrieve:** vector search in Qdrant, or GraphRAG. GraphRAG matches entities
   in the question, expands to related entities, and ranks the connected articles.
4. **Generate:** a grounded prompt tells the model to answer only from the
   passages, say when information is missing, and cite `[passage_id | title]`.
5. **Evaluate:** DeepEval `FaithfulnessMetric` with a local Llama 3 judge.

## Screenshots

**Grounded answer from the LightRAG index**

![LightRAG answer](assets/lightrag_answer.png)

**Query-focused knowledge graph:** entities linked to "OpenAI" and "Codex"

![Query-focused knowledge graph](assets/query_knowledge_graph.png)

**Evidence panel:** matched entities, expanded entities, and the ranked source articles

![Graph retrieval evidence](assets/graph_evidence.png)

## Evaluation

| Pipeline | Mean faithfulness (DeepEval) |
|---|---|
| Baseline: top-k vector retrieval | 0.80 |
| Improved: wider retrieval + hybrid rerank + evidence check | **0.90** |

The baseline usually found the right article but sometimes passed chunks that
lacked the exact fact needed. The improved pipeline searches more widely, then
selects the chunk that actually contains the answer evidence. The full analysis is
in the [notebook](notebooks/rag_pipeline_and_evaluation.ipynb).

## Run it locally

**Prerequisites:** Python 3.11+, [Ollama](https://ollama.com), and Docker (for Qdrant).

```bash
pip install -r requirements.txt

# local models
ollama pull llama3
ollama pull mistral
ollama pull nomic-embed-text

# vector database
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant

# 1) scrape a fresh news corpus -> data/news_articles.csv
python scripts/scrape_news.py --target 500

# 2) launch the app, then click "Build LightRAG Index"
streamlit run streamlit_rag_app.py
```

All settings are optional environment variables; see [`.env.example`](.env.example).
The scraped articles and generated indexes aren't committed, because the article
text belongs to the publishers. Step 1 rebuilds them.

## Repository layout

```
streamlit_rag_app.py     # Streamlit GraphRAG chatbot (LightRAG + Qdrant + Ollama)
scrapy_news_spider.py    # Scrapy RSS -> article spider
scripts/scrape_news.py   # runs the spider and writes data/news_articles.csv
notebooks/
  rag_pipeline_and_evaluation.ipynb   # chunking, embeddings, retriever, prompt,
                                      # guardrails, DeepEval baseline vs improved
data/                    # generated locally (gitignored)
assets/                  # screenshots
```

## Tech stack

**Retrieval & LLMs:** LightRAG, Qdrant, NetworkX, Ollama (Llama 3, Mistral,
nomic-embed-text), sentence-transformers · **Data:** Scrapy, pandas, NumPy ·
**App:** Streamlit · **Evaluation:** DeepEval
