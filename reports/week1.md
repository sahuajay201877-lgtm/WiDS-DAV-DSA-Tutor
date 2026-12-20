# Week 1 Report

## Task 0: First LLM Call and Baseline Evaluation

### Setup

- **Provider:** Groq
- **Model:** `openai/gpt-oss-120b`
- **API endpoint:** `https://api.groq.com/openai/v1`
- **Interface:** OpenAI-compatible API
- **RAG:** Disabled for baseline evaluation (`--no-rag`)

### 1. Basic DSA Question Evaluation

Tested the model with questions covering:

1. Binary Search
2. Stack vs Queue
3. Dijkstra's Algorithm with Negative Edge Weights
4. Bottom-Up Heap Construction
5. Disjoint Set Union with Path Compression
6. Lyndon Factorization
7. Sqrt Tree

The model generally handled standard DSA questions reasonably well. However, its answers sometimes contained incomplete explanations due to response truncation.

### 2. Hallucination Identified

**Question:**

According to the standard competitive programming Sqrt Tree, what are its query and update complexities? Do not confuse it with Square Root Decomposition.

**Model's response:**

The model described a block-based structure with block size approximately `sqrt(n)`. It claimed:

- Range query: O(sqrt(n))
- Point update: O(1)
- Range update: O(sqrt(n))

**Correct understanding:**

The standard competitive-programming Sqrt Tree is a static range-query data structure.

- Range query: O(1)
- Preprocessing: O(n log log n)
- Space: O(n log log n)
- Updates: Not supported efficiently by the standard static structure; rebuilding may be required.

**Reference:** https://cp-algorithms.com/data_structures/sqrt-tree.html

**Why this is a hallucination:**

The model confused Sqrt Tree with Square Root Decomposition. Even when explicitly instructed not to make this confusion, it confidently explained the wrong data structure and gave incorrect complexity claims.

### 3. System Prompt Experiment

Tested two different system prompts using the same question about the Two Pointers technique.

- **Normal tutor prompt:** Asked for a beginner-friendly explanation with one small example and a maximum of five sentences.
- **Pirate prompt:** Asked the model to respond as a pirate.

The model changed its tone and response style according to the system prompt. This demonstrated that system instructions can influence the model's output.

### 4. Observations

- The model handles common DSA concepts reasonably well.
- It can confuse closely related or niche data structures.
- Explicit instructions do not always prevent hallucinations.
- Some responses are truncated, so output completeness must also be evaluated.
- System prompts are useful for controlling response style and level of explanation.

### 5. Conclusion

The baseline LLM is useful for answering general DSA questions, but its answers cannot always be trusted without verification. This motivates building a RAG-based DSA Tutor that retrieves relevant and reliable reference material before generating answers.

## Task 1: Fixed-size chunking

- Articles processed: 164
- Total chunks: 1,858
- Median chunk size: 1,000 characters
- Minimum chunk size: 108 characters
- Maximum chunk size: 1,000 characters

### Problems observed

1. A chunk in the bitmask article ended mid-sentence: "By subtracting from the mask s one unit, we will remove ...". Its continuation appeared in the next chunk.
2. A chunk included the "Practice Problems" heading and links. Fixed-size chunking cannot identify irrelevant sections.

These boundaries can hurt retrieval because a retrieved chunk may contain incomplete explanations or irrelevant content.
## Task 1: Heading-aware and size-aware chunking

### Level 2: Heading-aware chunking

- Articles processed: 164
- Total chunks: 1,048
- Minimum chunk size: 31 characters
- Median chunk size: 966 characters
- Maximum chunk size: 15,775 characters

Heading-aware chunking preserves semantic sections and removes irrelevant sections such as Practice Problems and References.

However, some sections were too small, while others were excessively large.

### Level 3: Size-aware chunking

- Articles processed: 164
- Total chunks: 1,124
- Minimum chunk size: 62 characters
- Median chunk size: 1,193 characters
- Maximum chunk size: 7,061 characters

Size-aware chunking merges small sections and splits large sections at paragraph boundaries.

Code blocks are kept intact during splitting.

### Comparison and conclusion

Level 3 reduced the number of chunks larger than 2,500 characters from 152 to 16 and chunks smaller than 300 characters from 132 to 16.

The maximum chunk size remains above 2,500 because individual paragraphs or code blocks exceeding the limit are preserved rather than broken.

Level 3 provides a better balance between semantic coherence and chunk size, making it the final chunking strategy for the retrieval pipeline.

## Task 2: BM25 Retrieval

### Level 1: Tokenization and overlap scoring
- Implemented lowercase alphanumeric tokenization.
- Removed stopwords.
- Implemented distinct-token overlap scoring.

### Level 2: BM25
- Implemented document frequency (DF), inverse document frequency (IDF), term frequency (TF), and document-length normalization.
- Implemented BM25 scoring and top-k ranking.
- All Level 2 tests passed.

### Real corpus evaluation

1. Query: "fenwick tree prefix sum"
   - Successful.
   - Retrieved relevant Fenwick Tree sections at the top.

2. Query: "how do I order tasks so each comes after the ones it depends on"
   - Failed.
   - Expected concept: Topological Sorting.
   - BM25 struggled because the query vocabulary differed from the technical terminology in the corpus.

3. Query: "can I paint a graph with two colours"
   - Partial success.
   - Retrieved the relevant Bipartite Check article, but ranked it fourth.
   - Irrelevant tree-painting chunks ranked higher.

### Conclusion
BM25 works well when query terms overlap with document terminology. However, it struggles with natural-language paraphrases and semantic similarity.

### Level 3: BM25 Speed Optimization

- Implemented an inverted index mapping each term to documents containing it.
- Used NumPy vectorization to calculate BM25 scores.
- Avoided iterating over every document for every query term.

#### Benchmark

- Corpus size: 1,124 chunks
- Total searches: 500
- Total time: 0.0848 seconds
- Average search time: 0.170 ms

The optimized implementation scores only documents containing the query term, reducing unnecessary computation.

All Task 2 tests passed after optimization (11 passed).
### Comparison with rank-bm25

Installed and tested the rank-bm25 library using BM25Okapi.

Compared both implementations on five queries:
- fenwick tree prefix sum
- dijkstra shortest path
- segment tree range query
- topological sorting graph
- bipartite graph two colours

Observations:
- Both implementations returned identical top-5 document rankings for all five queries.
- Numerical scores differed because the IDF calculations differ.
- Our implementation uses a positive IDF formula.
- BM25Okapi uses a logarithmic IDF formula that can become negative for very common terms, followed by an epsilon-based correction.

Example IDF comparison:
- fenwick: ours 4.222, library 4.207
- tree: ours 1.551, library 1.313
- graph: ours 1.875, library 1.709

Conclusion:
Both implementations performed similarly on these five queries. Our IDF formula avoids negative IDF values naturally, while BM25Okapi applies a correction for negative values.

---

## Task 3: Meaning Search with Embeddings

- Implemented `cosine_similarity`, `normalize_rows`, `DenseRetriever` (with `.npy` caching), and `reciprocal_rank_fusion` (`HybridRetriever`).
- All Task 3 tests passed (7/7).

### Qualitative Comparison (MiniLM: `all-MiniLM-L6-v2`)
| Query | BM25 | Dense | Hybrid |
|---|---|---|---|
| `segment tree range query lazy propagation` | 4 relevant chunks | 2 relevant chunks | 4 relevant chunks |
| `dijkstra shortest path` | 2 Dijkstra chunks | 4 Dijkstra chunks | 4 Dijkstra chunks |
| `how to process vertices in dependency order in a directed graph` | Correct topic at rank 1 | 3 relevant chunks in top 3 | 3 relevant chunks in top 5 |

### Stronger Model (`BAAI/bge-small-en-v1.5`)
- On `"dijkstra shortest path"`, switching to `BAAI/bge-small-en-v1.5` (with query prefix) retrieved **5/5 Dijkstra chunks** in the top 5 (scores `0.821`–`0.835`), compared to 4/5 with MiniLM and 2/5 with BM25.

---

## Task 4: Benchmark and Retrieval Evaluation

Created and validated `benchmark/concept_set/ajaysahu.jsonl` (10 questions: 0 errors, 0 warnings). All Task 4 tests passed (3/3).

### Results on `mentors.jsonl` (10 questions, 1,124 chunks)
| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.38 | 0.62 | 0.65 | 0.78 | 0.63 |
| dense (`bge-small`) | 0.40 | 0.58 | 0.72 | 0.82 | 0.63 |
| hybrid (RRF) | **0.58** | **0.77** | **0.77** | 0.80 | **0.80** |

### Results on `ajaysahu.jsonl` (10 questions, 1,124 chunks)
| retriever | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---:|---:|---:|---:|---:|
| bm25 | 0.45 | **0.60** | **0.70** | **0.95** | **0.63** |
| dense (`bge-small`) | **0.50** | 0.50 | 0.65 | 0.70 | 0.62 |
| hybrid (RRF) | 0.35 | 0.55 | 0.65 | 0.90 | 0.54 |

### Failure Analysis
1. **`ajaysahu-02` (BM25 miss):** Asked about checking if a graph can be colored with two colors without naming "bipartite"; BM25 returned `hungarian-algorithm.md` and `euler_path.md`.
2. **`ajaysahu-04` (all retrievers missed):** Asked about "scheduling jobs with prerequisites" instead of "topological sort"; all three pulled `schedules/schedule-with-completion-duration.md` (job scheduling) instead of `graph/topological-sort.md`.
3. **`ajaysahu-08` (dense & hybrid miss):** Asked about comparing substrings in O(1); dense pulled `suffix-array.md` and `suffix-automaton.md` (related string structures) ahead of `string-hashing.md`.
4. **`ajaysahu-09` (dense & hybrid miss):** Asked about all-pairs shortest paths in a dense graph; dense pulled `dijkstra_sparse.md` and `mst_prim.md` instead of `all-pair-shortest-path-floyd-warshall.md`.
5. **`mentors-06` (BM25 & dense missed, hybrid hit):** Combining both rankings via RRF recovered `graph/topological-sort.md` in the top 5 on the mentors set.

### Takeaway
With only 10 questions per set, individual ranking flips cause noticeable variance between `mentors.jsonl` (where hybrid won with MRR 0.80) and `ajaysahu.jsonl` (where BM25 hit Recall@10 = 0.95). Combining both with **Hybrid (RRF)** is the safest general default for Week 1.

---

## Task 5: RAG with Citations

- Implemented `extract_citations`, `format_sources`, `build_messages`, and `check_citations` in `tutor/rag.py`.
- All Task 5 tests passed (and full `pytest tests/week1` passed).

### Qualitative Comparison: `"why does dijkstra fail with negative edges?"`
- **With RAG (`--retriever hybrid`):** Concise, accurate, and grounded with valid citations (`[S3]` `graph/dijkstra.md | Introduction`, `[S5]` `graph/dijkstra.md | Algorithm`). Zero fake citations.
- **Without RAG (`--no-rag`):** Verbose, truncated mid-table, and introduced a flawed counter-example (claimed Dijkstra could extract `B` at distance 5 before `A` at distance 2).

### Level 3: Out-of-Scope Test
Tested off-topic queries not present in CP-Algorithms (`"How do I center a div in CSS?"`, `"Explain the Raft consensus algorithm"`). Because the retriever always returns top-k chunks, BM25 pulled unrelated articles (e.g. `edmonds_karp.md`, `polynomial.md`, `manacher.md`), showing why the prompt's refusal rule is essential.
