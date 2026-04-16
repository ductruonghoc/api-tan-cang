# 🔧 Core Technical Mechanism: Advanced 3-Mode State Machine RAG

## I. Executive Summary

This system implements a **context-aware, multi-stage RAG (Retrieval-Augmented Generation)** pipeline that differs fundamentally from traditional RAG. Instead of a single retrieve-then-generate flow, it uses a **3-mode state machine** that:

1. **Discovers** relevant documents at summary level
2. **Confirms** ambiguous selections with the user via LLM intent classification
3. **Focuses** deep retrieval within locked documents using hybrid scoring
4. **Expands** contextually via BFS neighbor traversal when initial retrieval fails
5. **Self-evaluates** answer quality and retries with exploration if needed

---

## II. Traditional RAG vs. This Advanced Implementation

### Traditional RAG Flow
```
Query
  ↓
Embed query
  ↓
Search all chunks (global vector search)
  ↓
Retrieve top-K chunks
  ↓
Generate answer
  ↓
DONE (stateless, no feedback loop)
```

**Limitations:**
- ❌ No document-level filtering before chunk retrieval
- ❌ Treats all chunks equally regardless of source file quality
- ❌ Cannot handle ambiguous queries
- ❌ No user interaction capability
- ❌ No automatic retry or exploration if answer quality is low

### This System's Advanced Flow
```
Query
  ↓
[MODE 1: DISCOVERY]
  • Summary-level FAISS (doc_summary index)
  • 5W metadata filtering (what/which/who/why/when)
  • Hybrid scoring: WH_WEIGHT×wh_score + VECTOR_WEIGHT×vector_score
  ↓
  ├─ score > 0.80 → Lock file (auto-confirm)
  ├─ 0.50 ≤ score ≤ 0.80 → [MODE 2: CONFIRMING]
  └─ score < 0.50 → Reject, ask for new query
      ↓
    [MODE 2: CONFIRMING]
      • LLM intent classifier: YES/NO/AMBIGUOUS
      • User provides affirmation/rejection
      ↓
      ├─ YES → Lock file, go to MODE 3
      ├─ NO → Reset to MODE 1
      └─ AMBIGUOUS → Ask again
        ↓
        [MODE 3: FOCUSED RAG]
          • Hybrid chunk retrieval (FAISS + FTS5 keyword search)
          • Reciprocal Rank Fusion (RRF) scoring
          • BFS multi-file expansion (search neighbors)
          • Progressive probe strategy (1 → 3 → 9 files…)
          ↓
          ├─ score >= RRF_MIN and enough contexts → Generate answer
          └─ score < RRF_MIN or not enough→ Explore neighbors
            ↓
            Answer → [Self-Evaluation]
                ├─ good → Return
                ├─ bad → Retry with frontier reranking
                └─ ambiguous → Reset and retry once
```

**Advantages:**
- ✅ **Context-aware:** Respects document boundaries until locked
- ✅ **User-interactive:** Confirms ambiguous selections before deep retrieval
- ✅ **Stateful:** Persists session state for multi-turn conversations
- ✅ **Smart expansion:** BFS neighbor traversal when initial retrieval fails
- ✅ **Self-correcting:** LLM evaluates answer quality and triggers retries
- ✅ **Fallback strategy:** Graceful degradation to DISCOVERY if FOCUSED exhausts levels

---

## III. Core Technical Components

### A. Data Layer: Hierarchical Chunk Structure

```
MediaFile
  │
  └─→ MediaChunk (parent chunks)
       │
       └─→ MediaChunk (child chunks) ← Embedded in FAISS
```

**Why two-level chunking?**
- **Parent chunks:** Preserve context (larger tokens, no embedding)
- **Child chunks:** Efficiently embed (smaller, semantic units)
- **Retrieved as:** Child chunk ID → Find parent for context → Return parent content

**Example:**
```
Parent:  "[Page 1-2] Full legal document section (1000 tokens)"
 ├─ Child 1: "Ngành A có trách nhiệm…" (100 tokens) → FAISS ID #42
 ├─ Child 2: "Phải thực hiện trong 30 ngày…" (95 tokens) → FAISS ID #43
 └─ Child 3: "Vi phạm sẽ bị phạt…" (80 tokens) → FAISS ID #44

Retrieval: Query → Match child #42 → Fetch parent → Return parent context
```

### B. Two FAISS Indices

#### 1. **doc_summary Index** (Mode 1)
- **What:** One vector per MediaFile (document-level)
- **How:** Summarize full document text → single embedding
- **Use:** Discovery mode — find best **files** not chunks
- **Speed:** Fast (one vector per ~100 documents)
- **Scoring:** Direct cosine similarity

#### 2. **chunk Index** (Mode 3)
- **What:** Multiple vectors per MediaFile (chunk-level)
- **How:** Embed all child chunks separately
- **Use:** Focused mode — find best **chunks** within locked file(s)
- **Speed:** ~1-10 vectors per file depending on length
- **Scoring:** Hybrid (FAISS + FTS5 via RRF)

### C. The 5W Metadata System

**Purpose:** Pre-filter documents before vector search using noun phrases for keyword search.

**Framework (What, Which, Who, Why, When):**

| Field | Meaning | Example | Length | Type |
|-------|---------|---------|--------|------|
| `what` | Main entity/event | "Chiến dịch Marketing Tết 2026" | 5-10 words, ~150 chars | Noun phrase |
| `which` | Category/classification | "Kênh Digital - Facebook Ads" | 3-7 words, ~100 chars | Noun phrase |
| `who` | Stakeholder/authority | "Phòng Marketing" | 3-5 words, ~80 chars | Noun phrase |
| `why` | Purpose/goal | "Để tăng nhận diện thương hiệu 20%" | 10-15 words, ~150 chars | Noun phrase |
| `when` | Timeframe | "Tháng 01/2026" | 3-5 words, ~80 chars | Noun phrase |

**Extraction Process:**
```python
User Query: "Tìm công văn của Phòng Marketing về chiến dịch Tết 2026"
    ↓
[LLM Router - Fast Model]
    ↓
FileMetadata(
    what="Chiến dịch Tết 2026",
    which="Công văn hành chính",
    who="Phòng Marketing",
    why="Quy định chiến dịch marketing",
    when="Tháng 01/2026"
)
```

**Scoring Algorithm (Hybrid Score):**
```
wh_score = Σ(matched_field_weight × field_match_score)

Field weights (5W framework):
  what=0.30  (main entity)
  which=0.25 (category/classification)
  who=0.25   (stakeholder)
  when=0.15  (timeframe)
  why=0.05   (purpose)

hybrid_score = wh_score × 0.40 + vector_score × 0.60
                └─ metadata  └─ semantic similarity
```

**Example Calculation:**
```
Document has:
  • what="Chiến dịch Tết 2026" vs Query what="Chiến dịch Tết" → Token match: 1.0 × 0.30 = 0.30
  • which="Công văn hành chính" vs Query which="Công văn" → Match: 1.0 × 0.25 = 0.25
  • who="Phòng Marketing" vs Query who="Phòng Marketing" → Match: 1.0 × 0.25 = 0.25
  • when="Tháng 01/2026" vs Query when="Tháng 01/2026" → Match: 1.0 × 0.15 = 0.15
  • why="Quy định chiến dịch" vs Query why="Chiến dịch" → Keyword match: 0.5 × 0.05 = 0.025
                                                                         ──────────────
wh_score = 0.975

vector_score (cosine similarity) = 0.78

hybrid_score = 0.975 × 0.40 + 0.78 × 0.60 = 0.39 + 0.468 = 0.858
```

---

## IV. Mode-by-Mode Deep Dive

### Mode 1: DISCOVERY

**Entry Point:** Initial query with no saved session state

**Flow:**
```
1. Embed query → get query_vector
2. Extract 5W metadata from query
3. Search doc_summary index → top-3 candidates
4. For each candidate:
     - Fetch MediaFile 5W metadata
     - Compute wh_score (field matching)
     - hybrid_score = 0.4 × wh_score + 0.6 × vector_score
5. Pick best file (highest hybrid_score)
6. Decide based on score:
     - score > 0.80 → Auto-lock (goto MODE 3)
     - 0.50 ≤ score ≤ 0.80 → Ask user (goto MODE 2)
     - score < 0.50 → Reject, ask new query
```

**Key Thresholds:**
- `_SCORE_HIGH = 0.80` — High confidence, auto-lock
- `_SCORE_MID = 0.50` — Ambiguous, ask user
- Everything below: Search again

**Session Storage:**
```python
user_state.top_k_file_ids = [best_file_id, 2nd_best, 3rd_best]
# Used later for BFS expansion in MODE 3
```

**Example:**
```
Query: "Quy định về lương năm 2024 từ Bộ Tài chính"

Extracted metadata:
  who="Bộ Tài chính", how="Quy định", why="lương", when="2024"

FAISS top-3 candidates:
  1. File#42 "Thông tư Bộ TC 2024" - vector: 0.85, wh: 0.92 → hybrid=0.889 ✓ AUTO-LOCK
  2. File#51 "Quyết định Bộ LD 2023" - vector: 0.72, wh: 0.65 → hybrid=0.691
  3. File#73 "Công văn Bộ KH 2024" - vector: 0.68, wh: 0.40 → hybrid=0.576

Action: Lock File#42, go to MODE 3
```

---

### Mode 2: CONFIRMING

**Entry Point:** MODE 1 returned 0.50 ≤ score ≤ 0.80

**Flow:**
```
1. Display to user: "Tôi tìm thấy tài liệu '{file_name}' có liên quan. 
                     Bạn muốn hỏi về tài liệu này không?"
2. Save pending state:
     user_state.mode = CONFIRMING
     user_state.pending_file_id = file_id
     user_state.pending_file_name = file_name
     user_state.pending_question = original_query
   (Wait for user response)
3. Classify response with LLM:
     llm_router.classify(user_response) → YES / NO / AMBIGUOUS
4. Act on classification:
     ├─ YES → user_state.locked_file_id = pending_file_id
     │        user_state.mode = FOCUSED
     │        If pending_question exists, answer it immediately
     │        else ask user to ask their question
     │
     ├─ NO  → Reset to DISCOVERY (clear all state)
     │        Return: "Không vấn đề, hãy thử câu hỏi khác"
     │
     └─ AMBIGUOUS → Ask again
                     Return: "Bạn vui lòng trả lời Đúng hoặc Không"
```

**Intent Classifier Prompt:**
```
System: "You are a binary intent classifier. 
        Classify as exactly: YES, NO, AMBIGUOUS. 
        Return ONLY that single word."

User: "Đúng, tôi muốn hỏi về tài liệu này"
→ YES

User: "Không, tìm cái khác"
→ NO

User: "Có lẽ, nhưng tôi cũng muốn xem file khác"
→ AMBIGUOUS
```

**Vietnamese Keywords:**
- **YES:** đúng, phải, có, ok, ừ, vâng, đồng ý, chính xác
- **NO:** không, sai, nhầm, không phải, ko

---

### Mode 3: FOCUSED RAG with BFS Expansion

**Entry Point:** File locked (from MODE 1 auto-lock or MODE 2 YES)

**Architecture: Multi-Level BFS Expansion**

```
Level 0 (seed files)
  • Start: user_state.top_k_file_ids = [file_42, file_51, file_73]
  • Rerank by: cosine(query_vector, file_summary_vector)
  • Order: [42, 51, 73] → probe best first
  
Level 1 (immediate neighbors)
  • Fetch similar files: media_similarity.score where media1_id=42
  • Example neighbors: [file_88, file_95]
  
Level 2 (neighbors of neighbors)
  • From file_88: find similar files
  • Expand frontier
  
> Level 3: Stop (MAX_EXPAND_LEVELS=3)
```

**Probe Strategy: Progressive Inner Loop**

For each level, instead of querying all frontier files at once, use **multiplicative probing:**

```
Level 0, Frontier = [42, 51, 73, 88, 95]

Probe 1: Query frontier[:1]   = [42]
         → top_score=0.003 < RRF_MIN (0.005)? → FAIL, continue
         
Probe 2: Query frontier[:3]   = [42, 51, 73]
         → top_score=0.008 >= RRF_MIN? → ✓ SUCCESS, generate answer
         
(if scored well: return result)
(if not: Probe 3: frontier[:9], etc.)
```

**Why Multiplicative?** Exponential discovery with few probes:
- Probe 1: 1 file
- Probe 2: 3 files  
- Probe 3: 9 files
- Probe 4: 27 files...

Saves expensive LLM calls by trying small batches first.

#### Hybrid Chunk Retrieval (Core Algorithm)

**Two-Index Fusion:**

```
Input:
  • query_vector (from embedder)
  • query_text (original user question)
  • file_ids (locked files or frontier batch)
  
Step 1: FAISS Vector Search (semantic similarity)
  ↓
  faiss_store.search_by_ids(query_vector, file_ids, top_k=10)
  → [(chunk_id, cosine_score), ...]
  
Step 2: FTS5 Keyword Search (lexical matching)
  ↓
  SELECT chunk_id FROM media_chunks_fts
  WHERE content MATCH 'keyword1*' AND 'keyword2*' AND...
  LIMIT 10
  → [chunk_id, ...]
  
Step 3: Reciprocal Rank Fusion (RRF)
  ↓
  For each chunk_id:
    rrf_score = 1/(K+rank_vector) + 1/(K+rank_keyword)
    where K=60 (smoothing constant)
    
  Result: [(chunk_id, rrf_score), ...] sorted descending

Step 4: De-duplication by Parent
  ↓
  Multiple children of same parent? → Keep highest-score only
  
Output: Top-N context items (sorted by RRF score)
```

**Why RRF?** Combines two independent ranking signals:
- **Semantic:** Vector embeddings capture meaning
- **Lexical:** Keywords capture exact terminology

"Customer" (vec high, kw low) + "purchase order" (vec mid, kw high) = good balance

**RRF Formula Deep Dive:**

```python
K = 60  # Smoothing parameter (tunable)

# If a chunk ranks #1 in both signals
rrf = 1/(60+1) + 1/(60+1) = 0.0333

# If a chunk ranks #1 in vector but not in keywords
rrf = 1/(60+1) + 1/(60+999) ≈ 0.0333

# If a chunk ranks #100 in both
rrf = 1/(60+100) + 1/(60+100) = 0.0111

# The large K smooths outliers and prevents one-signal domination
```

**FTS5 Query Sanitization:**

```python
def _prepare_fts_query(query_text: str):
    # Input: "Quy định lương tối thiểu 2024"
    cleaned = "Quy định lương tối thiểu 2024"  # remove special chars
    tokens = ['"Quy"*', '"định"*', '"lương"*', '"tối"*', '"thiểu"*', '"2024"*']
    return " AND ".join(tokens)
    # → '"Quy"* AND "định"* AND "lương"*...'
    # FTS5 prefix search: matches "Quy định..." anywhere in document
```

**Multi-File Merging:**

When probing multiple files (frontier[:3]), retrieve from each and merge:

```
Query 3 files: [42, 51, 73]

From file 42:
  ├─ chunk#101 (parent#1) score=0.50
  ├─ chunk#102 (parent#1) score=0.48  [DUPE parent, drop]
  └─ chunk#103 (parent#2) score=0.40

From file 51:
  ├─ chunk#201 (parent#10) score=0.45
  └─ chunk#202 (parent#11) score=0.38

From file 73:
  ├─ chunk#301 (parent#20) score=0.35
  └─ chunk#302 (parent#21) score=0.32

Merge (dedupe by parent):
  1. parent#1: score=0.50
  2. parent#2: score=0.40
  3. parent#10: score=0.45
  4. parent#11: score=0.38
  5. parent#20: score=0.35

Top-5 sorted: [p#1:0.50, p#10:0.45, p#2:0.40, p#11:0.38, p#20:0.35]
```

---

### Mode 3: Self-Evaluation Loop

**After Answer Generation:**

```
LLM generates answer + thinking
  ↓
[Call LLM Router Evaluator]
  ├─ "good" → Return answer as-is ✓
  │
  ├─ "bad" → Check retry possibility
  │   ├─ current_level < 2 ? → Rerank frontier & retry (no more retries allowed)
  │   └─ else → Reset to DISCOVERY, apologize
  │
  └─ "ambiguous" → 
      ├─ first_attempt ? → Rerank frontier & retry once (then mark second attempt)
      └─ second_attempt ? → Reset to DISCOVERY, apologize
```

**Evaluation Criteria (Judgment Prompts):**

The router LLM examines:
1. **Relevance:** Does answer address the question?
2. **Completeness:** Are key points covered?
3. **Confidence:** Does retrieved context support the answer?
4. **Language:** Is Vietnamese accurate?

**Retry Strategy:**

```python
if evaluation == "bad":
    user_state.top_k_file_ids = await _rerank_frontier(
        user_state.top_k_file_ids,  # [42, 51, 73]
        query_vector                # Rescore by current query
    )
    # Might reorder to [51, 42, 73] based on current query
    # Next attempt tries file 51 first instead
    return await answer_query(
        session=session,
        question=question,
        user_id=user_id,
        call_again_enabled=True,        # 2nd attempt allowed
        previous_level=user_state.current_level,
    )
```

---

## V. Data Persistence & Similarity Graph

### Ingest-Time Similarity Computation

**When a new file is ingested:**

```
1. Encode document summary → summary_vector
2. FAISS search: find_top_N_similar(summary_vector, top_k=10, exclude_self)
3. For each neighbor file:
     • Fetch 5W metadata both ways
     • Compute hybrid score (WH + vector)
     • If hybrid_score >= 0.30 → Create MediaSimilarity edge
4. Persist edges: canonical ordering (id_a < id_b) to avoid dupes
```

**MediaSimilarity Table:**

```
media1_id | media2_id | score    | created_at
-----------|-----------|----------|------------
42         | 51        | 0.7842   | 2024-03-15
42         | 88        | 0.6501   | 2024-03-15
51         | 73        | 0.5923   | 2024-03-15
...
```

**Reuse in BFS:**

During MODE 3 FOCUSED, when a probe fails:
```
current_frontier = [42, 51, 73]

neighbors_of_42 = [88, 95]  (from similarity edges)
neighbors_of_51 = [88, 102]
neighbors_of_73 = [95]

next_frontier = [88, 95, 102]  (deduplicated)

Advance to Level 1, rerank, probe again
```

---

## VI. Performance Characteristics

### Computational Cost

| Stage | Operation | Cost | Time |
|-------|-----------|------|------|
| Query embedding | Encoder forward | O(query_len) | ~5ms |
| 5W extraction | LLM call (router) | O(1) | ~50ms |
| FAISS summary search | Vector ANN | O(log N) | ~1-2ms |
| Per-file hybrid score | Python loop | O(candidate_count) | ~5-10ms |
| FAISS chunk search | Vector ANN + FTS5 | O(log M) | ~10-50ms |
| RRF fusion | Merge + sort | O(results log results) | ~1-5ms |
| Answer generation | LLM complete | O(context_len) | ~1-5s |
| Self-evaluation | LLM judge | O(answer_len) | ~500-1500ms |
| **Total (MODE 3)** | | | ~2-7s |

### Memory Usage

- **FAISS indices:** In-memory (RAM only, not disk)
  - doc_summary: ~100 docs × 768-dim × 4 bytes = ~300KB
  - chunk index: ~1M chunks × 768-dim × 4 bytes = ~3GB (typical)
  
- **SQLite:** On-disk only (standard DB)
  
- **Session state:** ~1KB per user (redis/RAM)

### Scalability

| Component | Limit | Mitigation |
|-----------|-------|-----------|
| FAISS index size | ~100M vectors | Use index compression, sharding |
| Query latency | Grows with corpus size | Pre-filter by 5W metadata |
| BFS expansion | Exponential growth | Limit MAX_EXPAND_LEVELS=3 |
| LLM calls | Rate limits | Cache results, batch queries |

---

## VII. Key Differentiators from Traditional RAG

| Aspect | Traditional RAG | This System |
|--------|------------------------|------------------------------------|
| **Retrieval Scope** | All chunks globally | Scoped by document (FOCUSED mode) |
| **Filtering** | Only embedding-based | 5W metadata pre-filter |
| **Document Selection** | Implicit (chunk ranking) | Explicit (locked file) |
| **User Interaction** | None (batch mode) | Interactive confirmation (MODE 2) |
| **State Management** | Stateless | Persistent session state (BFS level, frontier) |
| **Expansion Strategy** | Fixed top-K | Adaptive BFS with probing |
| **Answer Quality** | Fire-and-forget | Self-evaluated with retry |
| **Failure Handling** | Partial/wrong answer | Graceful fallback to DISCOVERY |
| **Context Granularity** | Chunk-level | Hierarchical (file→parent→child) |
| **Scoring** | Single signal (vector) | Hybrid (vector + keyword + metadata) |

---

## VIII. Configuration Tuning

### Critical Thresholds

```python
# discovery_service.py / query_service.py

_SCORE_HIGH = 0.80          # Auto-lock threshold (increased → more auto-locks)
_SCORE_MID  = 0.50          # Confirm-ask threshold (decreased → more confirmations)
_RRF_MIN    = 0.005         # Chunk relevance floor (increased → stricter filtering)
_MAX_EXPAND_LEVELS = 3      # BFS depth (increased → more expansion, slower)
_EXPAND_TOP_N = 2           # Neighbors per BFS node (increased → wider search)

# media_picker.py

WH_WEIGHT = 0.40            # 5W weight (increased → more metadata influence)
VECTOR_WEIGHT = 0.60        # Vector weight (increased → more semantic influence)
VECTOR_POOL = 20            # Candidates before scoring (increased → better selection)
FINAL_TOP_K = 5             # Results returned (increased → more options, slower)

# Within WH scoring:
_FIELD_WEIGHTS = {
    "how":   0.35,          # Document type weight
    "who":   0.25,          # Authority weight
    "when":  0.20,          # Date weight
    "why":   0.10,          # Topic weight
    "which": 0.10,          # Scope weight
}
```

### Tuning Guidelines

**For higher recall (find more relevant documents):**
- Lower `_SCORE_HIGH` (0.80 → 0.75)
- Lower `_SCORE_MID` (0.50 → 0.40)
- Increase `WH_WEIGHT` to emphasize metadata
- Increase `_EXPAND_TOP_N` for broader BFS

**For higher precision (fewer false positives):**
- Raise `_SCORE_HIGH` (0.80 → 0.85)
- Raise `_RRF_MIN` (0.005 → 0.010)
- Decrease `WH_WEIGHT` to rely more on semantics
- Decrease `_EXPAND_TOP_N` for focused search

**For faster response:**
- Decrease `_MAX_EXPAND_LEVELS` (3 → 2)
- Decrease `VECTOR_POOL` (20 → 10)
- Decrease `_EXPAND_TOP_N` (2 → 1)

**For better user experience:**
- Increase `_SCORE_HIGH` to reduce confirmations
- Reduce `_MAX_EXPAND_LEVELS` to avoid long waits
- Increase `WH_WEIGHT` if 5W extraction is reliable

---

## IX. Error Handling & Fallbacks

### Exception Scenarios

```
DISCOVERY: No files found (summary_hits is empty)
  → Return: "Không tìm thấy tài liệu nào liên quan"
  → User retries with new query
  
CONFIRMING: User says NO
  → Reset all state
  → Return to MODE 1
  
FOCUSED: All probes fail (max RRF_MIN not met)
  → BFS expansion → next level
  → After MAX_EXPAND_LEVELS exhausted
  → Reset to MODE 1, apologize
  
FOCUSED: Answer evaluated as "bad" + already at level 2
  → No more retry allowed
  → Reset to DISCOVERY
  
FAISS index empty (no vectors indexed yet)
  → Log warning
  → Return empty results (triggers fallback)
  
FTS5 syntax error in query
  → Caught by _prepare_fts_query
  → Return empty keyword results (still have FAISS)
```

---

## X. Future Enhancements

1. **Hierarchical BFS:** Use document similarity graph with weighted edges
2. **Adaptive Thresholds:** Learn optimal scoring from user feedback
3. **Multi-turn Context:** Track conversation history for follow-up questions
4. **Parallel Probing:** Execute multiple probes async instead of sequential
5. **Answer Caching:** Cache (question, answer) pairs by hash
6. **Knowledge Graph:** Build entity relationships for semantic expansion
7. **Active Learning:** Ask user to label ambiguous results for model improvement

---

## XI. Quick Reference

### State Transitions

```
START
  ↓
DISCOVERY → score > 0.80 → FOCUSED ✓
         → 0.50 ≤ score ≤ 0.80 → CONFIRMING
         → score < 0.50 → DISCOVERY (retry)

CONFIRMING → YES → FOCUSED ✓
          → NO → DISCOVERY
          → AMBIGUOUS → CONFIRMING (wait)

FOCUSED → Success (RRF >= min) → ANSWER ✓
       → Failure → BFS Level++ → FOCUSED
       → Max levels → DISCOVERY
```

### Critical Variables

```python
user_state.mode                # DISCOVERY, CONFIRMING, FOCUSED
user_state.locked_file_id      # Which file we're searching
user_state.top_k_file_ids      # Frontier for BFS expansion
user_state.current_level       # Which BFS level we're at (0-2)
user_state.pending_file_id     # During CONFIRMING
user_state.pending_question    # Deferred question to answer post-confirmation
```

---

## Glossary

- **FAISS:** Facebook AI Similarity Search (vector db library)
- **FTS5:** SQLite Full-Text Search 5 (keyword indexing)
- **RRF:** Reciprocal Rank Fusion (fusion algorithm)
- **BFS:** Breadth-First Search (traversal algorithm)
- **5W:** What, Which, Who, Why, When (noun phrases for keyword search)
- **Hybrid Score:** Combination of multiple ranking signals
- **State Machine:** Finite automaton with 3 modes
- **Frontier:** Current batch of files being explored
- **Self-Evaluation:** LLM judges answer quality
