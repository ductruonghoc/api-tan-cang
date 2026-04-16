# 5W Metadata Framework

## Overview

The system now uses an optimized **5W framework** (What, Which, Who, Why, When) for metadata extraction and keyword search. This replaces the previous 5WH model (who, how, why, when, which) with a more noun-phrase-centric approach designed for effective keyword-based filtering.

---

## Framework Definition

### 1. **What** (Cái gì)
- **Purpose:** Main entity or core event in the document
- **Examples:**
  - "Chiến dịch Marketing Tết 2026"
  - "Chính sách thưởng nhân viên"
  - "Quy trình tuyển dụng"
- **Length:** 5-10 words (~150 characters max)
- **Type:** Noun phrase (thực thể cụ thể)
- **Matching Strategy:** Token overlap

### 2. **Which** (Cái nào/Phân loại)
- **Purpose:** Category, classification, or type of document
- **Examples:**
  - "Kênh Digital - Facebook Ads"
  - "Hợp đồng dịch vụ"
  - "Báo cáo tài chính hàng quý"
  - "Thông tư hành chính"
- **Length:** 3-7 words (~100 characters max)
- **Type:** Noun phrase (phân khúc/phân loại)
- **Matching Strategy:** Token overlap
- **Weight in Scoring:** 0.25 (second highest) — identifies document type

### 3. **Who** (Ai)
- **Purpose:** Stakeholder, responsible party, or issuing authority
- **Examples:**
  - "Phòng Marketing"
  - "Bộ Tài chính"
  - "CEO"
  - "Ban Quản lý"
- **Length:** 3-5 words (~80 characters max)
- **Type:** Noun phrase (tên riêng/tổ chức)
- **Matching Strategy:** Substring match (flexible)
- **Weight in Scoring:** 0.25 (tied second highest)

### 4. **Why** (Tại sao)
- **Purpose:** Purpose, goal, or reason for the document
- **Examples:**
  - "Để tăng nhận diện thương hiệu 20%"
  - "Nhằm cải thiện hiệu suất operations"
  - "Quy định về quyền và nghĩa vụ"
- **Length:** 10-15 words (~150 characters max)
- **Type:** Noun phrase (mục đích/lý do)
- **Prefix Convention:** Start with "Để" or "Nhằm"
- **Matching Strategy:** Token overlap
- **Weight in Scoring:** 0.05 (supporting detail)

### 5. **When** (Khi nào)
- **Purpose:** Timeframe, date, or time period
- **Examples:**
  - "Tháng 01/2026"
  - "Quý 2/2025"
  - "Năm 2024"
  - "Mùa hè 2027"
- **Length:** 3-5 words (~80 characters max)
- **Type:** Formatted timeframe (not ISO date)
- **Format Convention:** "Tháng MM/YYYY" or "Quý Q/YYYY" or "Năm YYYY"
- **Matching Strategy:** Proximity scoring (closer dates score higher)
- **Weight in Scoring:** 0.15 (contextual)

---

## Scoring Algorithm

### Field Weights (Must Sum to 1.0)
```
what   = 0.30  (main entity — highest priority)
which  = 0.25  (category/classification)
who    = 0.25  (stakeholder)
when   = 0.15  (timeframe)
why    = 0.05  (purpose — supporting detail)
       ──────
       1.00
```

### Hybrid Score Calculation
```
wh_score = Σ(field_weight × field_match_score)

hybrid_score = wh_score × 0.40 + vector_score × 0.60
                └─ metadata filtering    └─ semantic similarity
```

### Example
```
Query:
  what:  "Chiến dịch Tết"
  which: "Công văn"
  who:   "Phòng Marketing"
  why:   null
  when:  "Tháng 01/2026"

Document:
  what:  "Chiến dịch Tết 2026"
  which: "Công văn hành chính"
  who:   "Phòng Marketing, Giám đốc"
  why:   "Để triển khai chiến dịch marketing"
  when:  "Tháng 01/2026"

Matching:
  • what:  "Chiến dịch Tết" ∩ "Chiến dịch Tết 2026" = 3/3 tokens → 1.0 × 0.30 = 0.30
  • which: "Công văn" ∩ "Công văn hành chính" = 2/2 tokens → 1.0 × 0.25 = 0.25
  • who:   "Phòng Marketing" ⊂ "Phòng Marketing, Giám đốc" → 1.0 × 0.25 = 0.25
  • why:   null (no filter)
  • when:  "Tháng 01/2026" = "Tháng 01/2026" → 1.0 × 0.15 = 0.15
                                                            ─────────
wh_score = 0.95

vector_score (semantic similarity) = 0.78

hybrid_score = 0.95 × 0.40 + 0.78 × 0.60 = 0.38 + 0.468 = 0.848
```

---

## Key Differences from 5WH

| Aspect | 5WH (Old) | 5W (New) |
|--------|-----------|---------|
| **Framework** | Who, How, Why, When, Which | What, Which, Who, Why, When |
| **Document Type** | `how` field (e.g., "Thông tư") | `which` field (category) |
| **Main Entity** | Not explicitly captured | `what` field (core subject) |
| **Timeframe Format** | ISO date (YYYY-MM-DD) | Natural format (e.g., "Tháng 01/2026") |
| **Focus** | Document metadata | Noun phrases for keyword search |
| **Scoring** | how: 0.35 weight | what: 0.30, which: 0.25 weight |

---

## Implementation Details

### Database Schema (MediaFile)
```python
meta_what:  String[150]  # Noun phrase: entity/event
meta_which: String[100]  # Noun phrase: category/classification
meta_who:   String[80]   # Noun phrase: stakeholder
meta_why:   String[150]  # Noun phrase: purpose/goal
meta_when:  String[80]   # Formatted timeframe
```

### Python Model (FileMetadata Dataclass)
```python
@dataclass
class FileMetadata:
    what:  Optional[str] = None   # 5-10 words, ~150 chars
    which: Optional[str] = None   # 3-7 words, ~100 chars
    who:   Optional[str] = None   # 3-5 words, ~80 chars
    why:   Optional[str] = None   # 10-15 words, ~150 chars
    when:  Optional[str] = None   # 3-5 words, ~80 chars
```

### Extraction (metadata_extractor.py)
- **Query extraction:** `extract_query_metadata(question: str) → FileMetadata`
- **Document extraction:** `extract_doc_metadata(full_text: str) → FileMetadata`
- Both use LLM (fast router model) with optimized prompts

### Matching Functions (media_picker.py)
```python
_match_what(query_val, doc_val)   # Token overlap
_match_which(query_val, doc_val)  # Token overlap
_match_who(query_val, doc_val)    # Substring match (flexible)
_match_when(query_val, doc_val)   # Proximity scoring
_match_tokens(query_val, doc_val) # Token overlap (for why)
```

---

## Best Practices for Keywords

To maximize effectiveness of keyword search:

1. **Use noun phrases** instead of full sentences
   - ✅ "Chiến dịch Marketing Tết 2026"
   - ❌ "Sự kiện triển khai chiến dịch marketing vào dịp Tết năm 2026"

2. **Prefer proper nouns and technical terms**
   - ✅ "Phòng Marketing", "Bộ Tài chính"
   - ❌ "Bộ phận", "Cơ quan"

3. **Use consistent timeframe format**
   - ✅ "Tháng 01/2026", "Quý 2/2025", "Năm 2024"
   - ❌ "01/2026", "January 2026", "2026"

4. **Include key business context in `which`**
   - ✅ "Kênh Digital - Facebook Ads"
   - ❌ "Digital Channel"

5. **Keep `why` actionable with purpose verbs**
   - ✅ "Để tăng nhận diện thương hiệu"
   - ❌ "Liên quan đến marketing"

---

## Tuning

### Field Weights
Adjust `_FIELD_WEIGHTS` in `engine/media_picker.py` if certain fields should be prioritized:
```python
_FIELD_WEIGHTS = {
    "what":   0.30,   # Decrease if too broad
    "which":  0.25,   # Increase for type-based filtering
    "who":    0.25,   # Increase if stakeholder is critical
    "when":   0.15,   # Adjust for temporal relevance
    "why":    0.05,   # Increase for topic-based filtering
}
```

### Hybrid Score Weight
Adjust `WH_WEIGHT` in `engine/media_picker.py`:
```python
WH_WEIGHT = 0.40   # Metadata influence: 40% WH, 60% semantic
```
- Increase (e.g., 0.50) if 5W extraction is highly reliable
- Decrease (e.g., 0.30) if vector similarity is more important

---

## Related Files

| File | Purpose |
|------|---------|
| `core/database.py` | MediaFile schema with 5W columns |
| `engine/metadata_extractor.py` | LLM-based extraction with prompts |
| `engine/media_picker.py` | Hybrid scoring and matching logic |
| `app/services/ingest_service.py` | Document processing and metadata assignment |
| `engine/prompt_templates.py` | Reference documentation for 5W framework |
| `MECHANISM.md` | Full system design documentation |
