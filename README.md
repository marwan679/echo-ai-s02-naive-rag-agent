# Session 02 — Naive RAG Agent

Hands-on lab and companion slide deck from **Echo INC. AI Internship Round #2**, covering **Chapter 5 of *Building AI Agents with LLMs, RAG, and Knowledge Graphs*** — from lexical retrieval and chunking to vector quantization, evaluation, and an end-to-end movie recommendation RAG pipeline.

---

## Contents

- [`S2_Naive_RAG_Agent.ipynb`](./S2_Naive_RAG_Agent.ipynb) — Complete walkthrough of lexical search, dense BERT embeddings, 8 text-splitting strategies, quantization, evaluation curves, and a ChromaDB + Mistral-7B RAG pipeline.
- [`Session-2.pptx`](./Session-2.pptx) — Companion slide deck explaining each stage and diagnosing where Naive RAG breaks.

---

## Concepts & Explanations

### 1. Naive RAG & Lexical Retrieval
- **Open-Book LLMs:** Retrieve relevant external passages at query time and pass them into the prompt (`Retrieve → Optimize → Augment → Generate`).
- **TF-IDF Baseline:** Uses `TfidfVectorizer(max_features=1000)` on 5,000 IMDB reviews and ranks via cosine similarity. Demonstrates a core lexical weakness: querying `"I want to watch a movie about zombie"` matches keyword overlap even when all top-5 hits are negative reviews advising against watching.
- **BM25 Scoring:** Visualizes how BM25 term-frequency saturation (`k1`) and document-length normalization (`b`) prevent repeated terms from dominating scores like raw TF-IDF.

### 2. Dense Embeddings
- **Contextual Vectors:** Extracts BERT (`bert-base-uncased`) token embeddings and `[CLS]` sentence embeddings across 10 `"bank"` sentences (financial vs. river senses) and visualizes them with t-SNE and a cosine similarity heatmap.
- **Key Lesson:** Vanilla BERT `[CLS]` vectors cluster tightly (`0.75–0.93`) and blur senses because BERT was not trained for sentence similarity—motivating dedicated bi-encoders like `all-MiniLM-L6-v2`.

### 3. Tokenization & Chunking Strategies
Explores 8 splitters with `langchain_text_splitters` and Hugging Face models:
1. Fixed-size token splitting without overlap (`TokenTextSplitter`)
2. Fixed-size token splitting with overlap
3. Newline character splitting (`CharacterTextSplitter`)
4. Recursive splitting (`RecursiveCharacterTextSplitter` with `["\n\n", "\n", " ", ""]`)
5. Markdown header splitting (`MarkdownTextSplitter`)
6. LaTeX section splitting (`LatexTextSplitter`)
7. HTML header splitting (`HTMLHeaderTextSplitter`)
8. **Proposition Chunking** using `chentong00/propositionizer-wiki-flan-t5-large` to decompose paragraphs into self-contained atomic facts.

### 4. Vector Storage, Quantization & Matryoshka Embeddings
- **ANN & Vector DBs:** Exact Flat search vs. IVF/HNSW indexes; FAISS vs. vector databases like ChromaDB.
- **Quantization:** Compresses `mixedbread-ai/mxbai-embed-large-v1` (1,024 dims) using `quantize_embeddings` into `binary` (16× smaller) and `int8` (2× smaller, calibrated on `fancyzhx/ag_news`).
- **Matryoshka Embeddings:** Evaluates `tomaarsen/mpnet-base-nli-matryoshka` vs. `tomaarsen/mpnet-base-nli` on `mteb/stsbenchmark-sts` across dimensions `768 → 8`, showing graceful degradation under truncation.

### 5. Retrieval Evaluation & End-to-End Movie Agent
- **Metrics:** Computes Precision@k, Recall@k, and Precision-Recall AUC (`0.72` on a 20-item example).
- **TMDB Movie RAG Pipeline:**
  - Downloads `tmdb_5000_movies.csv` from `alejandrowallace/tmdb-5000` via `hf_hub_download`.
  - Splits movie overviews with `NLTKTextSplitter(chunk_size=1500)`, embeds with `all-MiniLM-L6-v2`, and stores in `chromadb.Client()`.
  - Queries top-5 chunks (`retrieve_documents`) and generates answers (`generate_answer`) with `mistralai/Mistral-7B-Instruct-v0.1`.
  - **Takeaway:** Naive RAG stays faithful to retrieved chunks even when some retrieved movies are only loosely relevant—setting up Advanced RAG in Session 04.

---

## Setup & Usage

1. Open `S2_Naive_RAG_Agent.ipynb` in Google Colab (GPU recommended for `Mistral-7B-Instruct-v0.1` and `propositionizer-wiki-flan-t5-large`) or Jupyter.
2. Install dependencies in the first code cell:
   ```bash
   pip install tiktoken lxml sentencepiece llama-index datasets sentence_transformers langchain chromadb
   pip install -U langchain-text-splitters
   ```
3. Run cells sequentially. No paid API keys are required (`IMDB` and `tmdb-5000` datasets are fetched automatically).
