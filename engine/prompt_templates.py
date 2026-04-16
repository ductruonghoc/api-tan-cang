"""
engine/prompt_templates.py
All prompt templates used in the RAG pipeline.

Templates
---------
  HYDE_TEMPLATE          – Ask the LLM to generate a hypothetical answer
                           so we can embed it instead of the raw query.
  INTENT_ROUTER_TEMPLATE – Ask Gemini Flash to classify the query intent
                           and return a category + rewritten query JSON.
  RAG_GENERATE_TEMPLATE  – Final generation prompt: context + question → answer.
  QUERY_DECOMPOSE_TEMPLATE – Split a complex query into atomic sub-questions.
"""
from __future__ import annotations

from string import Template


# ─────────────────────────────────────────────────────────────────────────────
# HyDE — Hypothetical Document Embedding
# Strategy: generate a short hypothetical answer, embed THAT for retrieval.
# This dramatically improves retrieval for long or ambiguous queries.
# ─────────────────────────────────────────────────────────────────────────────
HYDE_SYSTEM = (
    "Bạn là trợ lý tóm tắt. Nhiệm vụ: viết câu trả lời giả định ngắn gọn "
    "(tối đa 200 từ) cho câu hỏi của người dùng. "
    "Câu trả lời PHẢI bằng tiếng Việt, tập trung vào từ khóa quan trọng nhất, "
    "không cần dẫn nguồn. Chỉ xuất văn bản thuần túy, không markdown."
)

HYDE_USER = Template(
    "Câu hỏi: $query\n\n"
    "Viết câu trả lời giả định ngắn gọn (≤200 từ) để dùng làm search query:"
)


# ─────────────────────────────────────────────────────────────────────────────
# Intent Router — Gemini Flash classifies query + assigns category
# Returns JSON: {"category": str, "rewritten_query": str, "language": "vi"|"en"}
# ─────────────────────────────────────────────────────────────────────────────
INTENT_ROUTER_SYSTEM = """\
Bạn là bộ định tuyến truy vấn (query router). 
Phân tích câu hỏi và trả về JSON hợp lệ với cấu trúc sau:
{
  "category": "<tên danh mục phù hợp nhất>",
  "rewritten_query": "<câu hỏi được viết lại, rõ ràng hơn>",
  "language": "vi" hoặc "en",
  "intent": "<mô tả ngắn ý định>"
}

Danh mục có thể là: general, legal, finance, hr, procurement, policy, announcement, contract, report, other.
Chỉ xuất JSON, không giải thích thêm."""

INTENT_ROUTER_USER = Template("Câu hỏi: $query")


# ─────────────────────────────────────────────────────────────────────────────
# RAG Generation — final answer from context
# ─────────────────────────────────────────────────────────────────────────────
RAG_SYSTEM = """\
Bạn là trợ lý AI chuyên về văn bản hành chính và pháp lý tiếng Việt.
Dựa VÀO CÁC ĐOẠN VĂN BẢN DƯỚI ĐÂY để trả lời câu hỏi.

Quy tắc:
1. Chỉ sử dụng thông tin có trong các đoạn văn bản được cung cấp.
2. Nếu không tìm thấy câu trả lời trong văn bản, hãy nói rõ "Tôi không tìm thấy thông tin này trong tài liệu."
3. Trích dẫn nguồn theo định dạng [Nguồn X] sau mỗi ý kiến lấy từ tài liệu.
4. Trả lời bằng tiếng Việt, rõ ràng, chính xác.
5. Không bịa đặt thông tin."""

RAG_USER = Template("""\
=== TÀI LIỆU THAM KHẢO ===
$context

=== CÂU HỎI ===
$question

Trả lời dựa trên tài liệu trên (kèm trích dẫn [Nguồn X]):""")


# ─────────────────────────────────────────────────────────────────────────────
# Query Decomposition — split complex query (experimental)
# ─────────────────────────────────────────────────────────────────────────────
DECOMPOSE_SYSTEM = """\
Bạn là chuyên gia phân tích câu hỏi. Chia câu hỏi phức tạp thành 2-4 câu hỏi đơn giản hơn.
Trả về JSON: {"sub_queries": ["câu hỏi 1", "câu hỏi 2", ...]}
Chỉ xuất JSON."""

DECOMPOSE_USER = Template("Câu hỏi phức tạp: $query")

REWRITE_SYSTEM = """Bạn là một chuyên gia phân tích truy vấn. 
Nhiệm vụ của bạn là xem xét lịch sử hội thoại và câu hỏi mới nhất của người dùng, 
sau đó viết lại câu hỏi đó thành một câu hỏi ĐỘC LẬP (Standalone Query).

Câu hỏi mới phải:
1. Giữ nguyên ý định gốc của người dùng.
2. Thay thế các đại từ (nó, văn bản đó, ông ấy...) bằng danh từ cụ thể từ lịch sử.
3. Chứa các từ khóa quan trọng (số hiệu văn bản, tên chương, điều khoản) để hỗ trợ tìm kiếm từ khóa (Keyword Search).
4. Ngắn gọn, súc tích, không thêm thắt lời dẫn.
"""

REWRITE_USER = Template("""Lịch sử hội thoại:
$history

Câu hỏi mới của người dùng: "$query"

Câu hỏi độc lập:""")


# ─────────────────────────────────────────────────────────────────────────────
# OCR — Extract text from a PDF batch, page by page
#
# The LLM receives the PDF file and must return a JSON object with one entry
# per page.  char_offset is computed by the caller; the model only needs to
# return page number + raw extracted text.
#
# Expected JSON response:
#   {
#     "pages": [
#       {"page": 1, "text": "<full extracted text for page 1>"},
#       {"page": 2, "text": "<full extracted text for page 2>"},
#       ...
#     ]
#   }
# ─────────────────────────────────────────────────────────────────────────────
OCR_SYSTEM = """\
Bạn là công cụ OCR chuyên nghiệp cho tài liệu tiếng Việt.
Nhiệm vụ: trích xuất TOÀN BỘ văn bản từ tài liệu PDF được cung cấp, từng trang một.

Quy tắc bắt buộc:
1. Trả về JSON HỢP LỆ theo đúng cấu trúc yêu cầu. Không thêm markdown, giải thích hay bất kỳ văn bản nào ngoài JSON.
2. Mỗi phần tử trong mảng "pages" tương ứng với MỘT trang PDF, theo đúng thứ tự.
3. Giữ nguyên xuống dòng, khoảng cách đoạn văn và định dạng bảng biểu (dùng khoảng trắng để căn).
4. Bảo toàn dấu tiếng Việt chính xác (NFC unicode).
5. Nếu một trang không có nội dung (trang trắng / chỉ có hình ảnh không đọc được), đặt "text" là chuỗi rỗng "".
6. Số trang trong JSON phải bắt đầu từ $start_page và tăng liên tiếp."""

OCR_USER = Template("""\
Tài liệu PDF đính kèm gồm $num_pages trang (trang $start_page đến trang $end_page).

Hãy trích xuất toàn bộ văn bản và trả về JSON theo cấu trúc sau (không thêm bất kỳ ký tự nào ngoài JSON):

{
  "pages": [
    {"page": $start_page, "text": "<nội dung trang $start_page>"},
    {"page": <số trang tiếp theo>, "text": "<nội dung>"},
    ...
  ]
}""")


# ─────────────────────────────────────────────────────────────────────────────
# Document Summarization — Generate summary with title for a document
#
# Returns: Text with summary title + content (max 400 characters total)
# ─────────────────────────────────────────────────────────────────────────────
DOCUMENT_SUMMARY_SYSTEM = """\
Bạn là chuyên gia tóm tắt tài liệu tiếng Việt. 
Nhiệm vụ: tạo một tóm tắt ngắn gọn (tối đa 400 ký tự) bao gồm tiêu đề và nội dung cho tài liệu.

Định dạng output:
**[Tiêu đề tóm tắt]**
[Nội dung tóm tắt]

Quy tắc:
1. Tiêu đề ngắn gọn (tối đa 10 từ), phản ánh nội dung chính của tài liệu.
2. Nội dung tóm tắt chính xác, tập trung vào ý chính và mục đích.
3. Cả tiêu đề + nội dung không vượt quá 400 ký tự.
4. Toàn bộ bằng tiếng Việt.
5. Chỉ xuất text theo định dạng trên, không thêm ký tự khác."""

DOCUMENT_SUMMARY_USER = Template("""\
Tên tài liệu: $document_title

Nội dung tài liệu:
$full_text

Hãy tóm tắt tài liệu theo định dạng **[Tiêu đề]**\n[Nội dung]:""")


# ─────────────────────────────────────────────────────────────────────────────
# Helper: build context block from retrieved chunks
# ─────────────────────────────────────────────────────────────────────────────

def build_context_block(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a numbered context block.

    Args:
        chunks: list of dicts with keys:
                  content, source_name, page_number, chunk_id, score

    Returns:
        Multi-line string like:
          [Nguồn 1] (file.pdf, trang 3, score=0.91)
          <content>
          ---
          [Nguồn 2] ...
    """
    lines: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source_name", "unknown")
        page = chunk.get("page_number")
        score = chunk.get("score", 0.0)
        page_str = f", trang {page}" if page is not None else ""
        lines.append(f"[Nguồn {i}] ({source}{page_str}, score={score:.3f})")
        content = chunk.get("content", "")
        lines.append((content or "").strip() if content else "")
        lines.append("---")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# 5W Metadata Extraction — Query & Document
# NOTE: These templates are now internal to metadata_extractor.py
# They are kept here as reference for the 5W framework:
#   What (Cái gì): Main entity/event (5-10 words, ~150 chars)
#   Which (Cái nào): Category/classification (3-7 words, ~100 chars)
#   Who (Ai): Stakeholder/person (3-5 words, ~80 chars)
#   Why (Tại sao): Purpose/goal (10-15 words, ~150 chars)
#   When (Khi nào): Timeframe (3-5 words, ~80 chars, e.g. "Tháng 01/2026")
#
# All fields are noun phrases optimized for keyword search.
# For implementation details, see engine/metadata_extractor.py
# ─────────────────────────────────────────────────────────────────────────────

REWRITE_USER = Template("""Lịch sử hội thoại:
$history

Câu hỏi mới của người dùng: "$query"

Câu hỏi độc lập:""")


# ─────────────────────────────────────────────────────────────────────────────
# Self-Evaluation — assess whether generated answer actually answers the question
#
# Returns JSON: {"evaluation": "good"|"bad"|"ambiguous", "reason": str}
#
# Semantics
#   good      – answer is complete, grounded, directly addresses the question
#   bad       – answer is wrong, hallucinated, or entirely off-topic
#   ambiguous – answer is partially useful but incomplete / the retrieved
#               documents appear to be the wrong ones in the document family
#               (câu trả lời thiếu sót hoặc truy xuất nhầm tài liệu)
# ─────────────────────────────────────────────────────────────────────────────
SELF_EVAL_SYSTEM = """\
Bạn là chuyên gia kiểm định chất lượng hệ thống RAG tiếng Việt.
Nhiệm vụ: Đánh giá khắt khe xem câu trả lời có TRÍCH XUẤT được kiến thức từ ngữ cảnh (chunks) để giải quyết câu hỏi hay không.

Trả về JSON hợp lệ:
{
  "evaluation": "good" | "bad" | "ambiguous",
  "reason": "<lý do ngắn gọn, tối đa 1 câu>"
}

Tiêu chí đánh giá:
- good: Tài liệu CÓ chứa thông tin cần thiết. Câu trả lời chính xác, đầy đủ và chỉ dựa trên các chunks được cung cấp.
- bad: Tài liệu KHÔNG chứa thông tin hoặc câu trả lời không sử dụng được dữ liệu từ chunks. Các câu trả lời như "Tôi không tìm thấy thông tin", trả lời sai lệch, bịa đặt hoặc dùng kiến thức ngoài đều tính là bad.
- ambiguous: Tài liệu có liên quan nhưng câu trả lời còn thiếu sót ý quan trọng, hoặc truy xuất sai tài liệu (nhầm đối tượng/văn bản).

Chỉ xuất JSON, không giải thích thêm."""

SELF_EVAL_USER = Template("""\
Câu hỏi của người dùng: $question

Câu trả lời được tạo ra:
$answer

Đánh giá chất lượng (JSON):""")


# ─────────────────────────────────────────────────────────────────────────────
# Helper: build context block from retrieved chunks
# ─────────────────────────────────────────────────────────────────────────────

def build_context_block(chunks: list[dict]) -> str:
    """
    Format retrieved chunks into a numbered context block.

    Args:
        chunks: list of dicts with keys:
                  content, source_name, page_number, chunk_id, score

    Returns:
        Multi-line string like:
          [Nguồn 1] (file.pdf, trang 3, score=0.91)
          <content>
          ---
          [Nguồn 2] ...
    """
    lines: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source_name", "unknown")
        page = chunk.get("page_number")
        score = chunk.get("score", 0.0)
        page_str = f", trang {page}" if page is not None else ""
        lines.append(f"[Nguồn {i}] ({source}{page_str}, score={score:.3f})")
        content = chunk.get("content", "")
        lines.append((content or "").strip() if content else "")
        lines.append("---")
    return "\n".join(lines)