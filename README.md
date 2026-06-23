# Financial Complaint RAG Chatbot

An intelligent Retrieval-Augmented Generation (RAG) system built to process, index, and retrieve insights from the Consumer Financial Protection Bureau (CFPB) consumer complaints database. This system uses dense semantic vector embeddings to understand the underlying intent of customer issues and extract highly contextual compliance records in milliseconds.

## 📁 Project Structure

```text
rag-complaint-chatbot/
├── .github/workflows/       # CI/CD pipelines
│   └── ci.yml
├── data/
│   ├── processed/           # Case-insensitive cleaned datasets
│   └── raw/                 # Original source complaints.csv (Git ignored)
├── notebooks/               # Milestone workflows (Isolated by Git branch)
│   ├── 01_eda_and_preprocessing.ipynb
│   ├── 02_chunking_and_indexing.ipynb
│   └── 03_retrieval.ipynb
├── src/                     # Production modules
│   └── __init__.py
├── vector_store/            # Serialized FAISS index and binary metadata
├── app.py                   # Main application entry point
├── requirements.txt         # Project dependencies
└── README.md

```

---

## 🌿 Git Branching Strategy

To maintain a clean production environment, the codebase is structurally isolated across distinct branches:

* **`main`**: Contains the core production modules (`src/`, `app.py`, etc.) and explicitly excludes exploratory Jupyter Notebooks.
* **`task-1`**: Dedicated tracking for exploratory data analysis and data engineering operations (`01_eda_and_preprocessing.ipynb`).
* **`task-2`**: Dedicated tracking for semantic chunk splitting and embedding index formulation (`02_chunking_and_indexing.ipynb`).
* **`task-3`**: Dedicated tracking for semantic retrieval validation routines (`03_retrieval.ipynb`).

---

## 🛠️ Tech Stack & Technical Specifications

| Component | Technical Selection / Parameter | Description |
| --- | --- | --- |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` | Maps raw text snippets to $384$-dimensional dense vector structures. |
| **Text Splitter** | `RecursiveCharacterTextSplitter` | Formats data tokens cleanly into chunk sizes of $500$ characters with a $50$-character overlap. |
| **Sampling Engine** | `train_test_split` (Stratified) | Extracts a representative sample of $15,000$ complaints maintaining product class distribution weights. |
| **Vector Engine** | `faiss.IndexFlatL2` | High-velocity localized CPU index optimization tracking geometric Euclidean distance metrics. |

---

## 🚀 Getting Started

### 1. Prerequisites

Ensure you are running Python 3.10+ (This system was tested and optimized on Python 3.14).

### 2. Installation & Environment Setup

Clone the repository, initialize your virtual environment, and install dependencies using the CPU-only fast binary wheel configuration to avoid heavy CUDA engine graphic requirements:

```bash
# Clone the repository
git clone [https://github.com/YOUR_USERNAME/rag-complaint-chatbot.git](https://github.com/YOUR_USERNAME/rag-complaint-chatbot.git)
cd rag-complaint-chatbot

# Set up virtual environment
python3 -m venv venv
source venv/bin/activate

# Install CPU-specific PyTorch distribution
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu) --no-cache-dir

# Install remaining requirements
pip install --prefer-binary -r requirements.txt

```

### 3. Running the Pipeline Step-by-Step

#### Step 1: Preprocessing Data

Place your raw CFPB `complaints.csv` dataset inside `data/raw/` and run the data cleaning script to normalize product categories via case-insensitive keyword mapping:

```bash
# Executing this yields ~210,990 clean rows with valid text narratives
python src/preprocessing.py 

```

#### Step 2: Vectorization & Indexing

Generate document text chunks and serialize your dense embeddings directly to your local file system:

```bash
# Processes ~39,946 chunks across 1,249 structural validation batches
python src/indexing.py

```

#### Step 3: Semantic Retrieval Search

Test the semantic "R" layer of your RAG architecture by feeding natural language search prompts into your FAISS vector index:

```bash
python src/retrieval.py

```

---

## 📈 Pipeline Validation Metrics

The retrieval module successfully eliminates keyword rigidity by matching intent. Query lookups evaluating standard payment/interest fee disputes return precise contexts with highly constrained geometric validation bounds ($\text{L2 Distance} \approx 0.42$).

---

## 🗺️ Roadmap

* **Task 4**: Integrate a lightweight, open-source Large Language Model (LLM) generation layer.
* **Task 5**: Construct a customized context injection prompt matrix to generate concise, hallucination-free summaries of financial data disputes.