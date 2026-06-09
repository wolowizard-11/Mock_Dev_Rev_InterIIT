# Graph Augmented Tool Calling 
 
An agentic pipeline engineered to decompose complex, multi-step natural language queries into deterministic, executable JSON tool-chains. By combining vector-space semantic search with edge-weighted graph networks and recursive relevance propagation, this framework surfaces critical API prerequisites that vanilla vector retrieval models frequently miss.
 
---

## 🏗️ Core Architecture
 
### 1. Vector & Graph-Augmented Retrieval
 
* **FAISS Vector Indexing:** Employs a fine-tuned `SentenceTransformer` (`local_toolbench_model`) to map out raw tool JSON definitions into a local dense vector space, enabling immediate cosine similarity lookups against user queries.
* **Edge-Weighted Topology:** Constructs a directed dependency graph (`nx.DiGraph`) using NetworkX where nodes represent independent tools, and edges represent programmatic argument type overlaps (output-to-input fields).
* **Backward BFS Relevance Engine:** Executes a backward Breadth-First Search (BFS) starting from initial semantic matches to pull implicit prerequisite APIs (such as authentication or configuration lookups). Re-ranking utilizes an exponential decay/annealing factor ($γ^t$) to propagate context scores down historical execution traces.
* **Maximal Marginal Relevance (MMR):** Applies an MMR filtering step (λ = 0.5) during multi-shot prompt assembly to pick diverse, non-overlapping examples for the context window, preventing semantic stagnation.

### 2. Multi-Stage Execution Pipeline
 
* **Phase 1: Task Decomposition (Thoughts):** Routes the user query and expanded tool context through `mistral-small-latest` to map out natural language reasoning steps, determining exactly which APIs to execute and why.
* **Phase 2: Structural Formatting (JSON Mode):** Processes the generated thoughts into a highly structured JSON array, tracking sequential execution variables across tasks via standard `$$PREV[i]` syntax.
---

## Setup & Execution
 
### 1. Installation

Ensure you have Python installed, then run the following command in your terminal to fetch the required dependencies:
```bash
pip install streamlit networkx sentence-transformers faiss-cpu mistralai google-generativeai scikit-learn matplotlib
```

### 2. File Download
 
Download the core script architecture and place them within the same working directory:
 
* `main.py` — The core application coordinator and Streamlit interface layer.
* `helper.py` — The graph compilation, BFS traversal, and vector search logic.
* `prompts.py` — The multi-stage prompt engineering blueprints.

### 3. API Key Configuration
 
Before initializing the pipeline, you must configure your access credentials:
 
* Open `main.py` and populate your Mistral AI token:
  ```python
  api_key_thoughts = "YOUR_MISTRAL_API_KEY"
  ```
 
* Open `Examples_Datagen.py` and populate your Google Gemini token:
  ```python
  API_KEY_GEMINI = 'YOUR_GEMINI_API_KEY'
  ```
  
### 4. Running the Dashboard
Launch the interactive layout interface directly from your terminal:
 
```bash
streamlit run main.py
```
 
Once the local host interface window initializes in your browser, upload your target toolset schema `.json` file and enter your natural language query. The application will render your tool dependency network visually alongside the structured execution payload.
 
---

## ⚙️ Optional: Handling New Toolsets
 
When adapting this pipeline to evaluate completely custom or unfamiliar API definitions, you should bootstrap a localized query-solution training set to guide the LLM's multi-shot context reasoning.
 
1. **Synthetic Generation:** Execute the synthetic data generation pipeline script:
   ```bash
   python Examples_Datagen.py
   ```
 
   This invokes `Gemini 1.5 Flash` to construct 50 complex query-thought dataset scenarios customized around your specific API parameters.
2. **Human Verification:** Programmatic filters flag invalid configurations, but generated query-solution pairs **must be reviewed and validated by a human** to ensure logical consistency.
3. **Prompt Expansion:** Update both orchestration prompt templates in `prompts.py` with your verified high-quality examples to scale output inference accuracy.
4. **Integration Hooks:** The required pipeline integration code snippet is natively stored in `main.py`. Simply locate and uncomment the required datagen execution blocks to inject your new training data targets.
