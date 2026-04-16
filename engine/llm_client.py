from __future__ import annotations
"""
engine/llm_client.py
Unified async LLM client supporting:
  - Google Gemini  (via google-generativeai)
  - Ollama         (via OpenAI-compatible HTTP API)
  - OpenAI         (via openai)
  - Groq Llama     (via groq)

All methods are async. The module exposes:
  get_llm_client()  → singleton LLMClient
  LLMClient.chat()  → async str
"""


import json
from functools import lru_cache
from typing import Optional

from core.config import get_settings
from core.logging_config import logger


class LLMClient:
    """
    Async LLM client with a simple chat interface.
    Provider is selected from Settings.LLM_PROVIDER.
    """

    def __init__(self, provider: Optional[str] = None) -> None:
        s = get_settings()
        self.provider = provider or s.LLM_PROVIDER
        self._settings = s
        self._gemini_client = None
        self._openai_client = None
        self._groq_client = None
        self._init_provider()

    def _init_provider(self) -> None:
        s = self._settings
        if self.provider == "gemini":
            if not s.GEMINI_API_KEY:
                raise ValueError(
                    "GEMINI_API_KEY is required when LLM_PROVIDER=gemini. "
                    "Set it in your .env file."
                )
            try:
                # Dùng SDK mới: google-genai
                from google.genai import Client
                self._genai_client = Client(api_key=s.GEMINI_API_KEY)
                logger.info("Gemini client initialised (model={})", s.GEMINI_GENERATOR_MODEL)
            except ImportError:
                raise ImportError("Check your google-genai installation. Run: pip install google-generativeai")

        elif self.provider in ("ollama", "openai", "chutes"):
            try:
                from openai import AsyncOpenAI
                
                if self.provider == "chutes":
                    if not s.CHUTES_API_KEY:
                        raise ValueError(
                            "CHUTES_API_KEY is required when LLM_PROVIDER=chutes. "
                            "Set it in your .env file."
                        )
                    self._oai = AsyncOpenAI(
                        base_url=s.CHUTES_BASE_URL,
                        api_key=s.CHUTES_API_KEY,
                        default_headers={"Authorization": f"Bearer {s.CHUTES_API_KEY}"}
                    )
                    logger.info("Chutes client initialised (model={})", s.CHUTES_MODEL)
                
                elif self.provider == "ollama":
                    self._oai = AsyncOpenAI(
                        base_url=f"{s.OLLAMA_BASE_URL}/v1",
                        api_key="ollama"
                    )
                    logger.info("Ollama client initialised (model={})", s.OLLAMA_MODEL)
                
                else:  # openai
                    base_url = getattr(s, 'OPENAI_BASE_URL', None)
                    if base_url:
                        self._oai = AsyncOpenAI(
                            base_url=base_url,
                            api_key=s.OPENAI_API_KEY
                        )
                        logger.info("OpenAI client initialised with custom base_url={} (model={})", base_url, s.OPENAI_MODEL)
                    else:
                        self._oai = AsyncOpenAI(api_key=s.OPENAI_API_KEY)
                        logger.info("OpenAI client initialised (model={})", s.OPENAI_MODEL)
            
            except ImportError:
                raise ImportError("Run: pip install openai")

        elif self.provider == "groq":
            if not s.GROQ_API_KEY:
                raise ValueError(
                    "GROQ_API_KEY is required when LLM_PROVIDER=groq. "
                    "Set it in your .env file."
                )
            try:
                from groq import Groq
                self._groq_client = Groq(api_key=s.GROQ_API_KEY)
                logger.info("Groq client initialised (model={})", s.GROQ_GENERATOR_MODEL)
            except ImportError:
                raise ImportError("Run: pip install groq")

    # ── core method ────────────────────────────────────────────────────────────

    async def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        model_override: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> str:
        """
        Send a system + user message, return assistant response as a string.

        Args:
            system_prompt:  System instruction.
            user_prompt:    User message.
            model_override: Override the default model for this call.
            max_tokens:     Max generation tokens.
            temperature:    Sampling temperature (0 = deterministic).

        Returns:
            Assistant response text.
        """
        s = self._settings

        if self.provider == "gemini":
            return await self._chat_gemini(
                system_prompt, user_prompt,
                model=model_override or s.GEMINI_GENERATOR_MODEL,
                # max_tokens=max_tokens,
                temperature=temperature,
            )
        elif self.provider == "groq":
            return await self._chat_groq(
                system_prompt, user_prompt,
                model=model_override or s.GROQ_GENERATOR_MODEL,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        elif self.provider == "chutes":
            return await self._chat_openai_compat(
                system_prompt, user_prompt,
                model=model_override or s.CHUTES_MODEL,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        elif self.provider == "openai":
            return await self._chat_openai_compat(
                system_prompt, user_prompt,
                model=model_override or s.OPENAI_MODEL,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        else:  # ollama or other
            model = model_override or s.OLLAMA_MODEL
            return await self._chat_openai_compat(
                system_prompt, user_prompt,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        
    async def evaluate(self, question: str, answer: str) -> str:
        """
        Self-evaluate whether the generated answer adequately addresses the question.
 
        Uses the fast router model to keep latency low.
 
        Args:
            question: The original user question.
            answer:   The LLM-generated answer to evaluate.
 
        Returns:
            One of: ``"good"``, ``"bad"``, ``"ambiguous"``.
              - ``"good"``      – answer is relevant and directly addresses the question.
              - ``"bad"``       – answer is irrelevant, hallucinated, or clearly wrong.
              - ``"ambiguous"`` – answer is partially relevant or uncertain.
        """
        s = self._settings
        router_model = None
        if self.provider == "gemini":
            router_model = s.GEMINI_ROUTER_MODEL
        elif self.provider == "groq":
            router_model = s.GROQ_ROUTER_MODEL
        elif self.provider == "openai":
            router_model = getattr(s, "OPENAI_ROUTER_MODEL", None) or s.OPENAI_MODEL
 
        system = (
            "You are an expert Vietnamese RAG (Retrieval-Augmented Generation) system quality inspector."
            "Task: Rigorously evaluate whether the answer correctly EXTRACTS knowledge from the context (chunks) to address the question."
            "Return evaluation word: \"good\" | \"bad\" | \"ambiguous\". Evaluation Criteria:\n"
            "  good      – the document CONTAINS the necessary information.\n"
            "  bad       – the document DOES NOT contain the information, or the answer fails to utilize the data from the chunks. Answers such as \"I cannot find the information,\" incorrect answers, hallucinations, or using external knowledge are all considered \"bad.\"\n"
            "  ambiguous – the document is relevant, but the answer misses key points or retrieves the wrong document (confuses subjects/texts).\n"
            "Return ONLY that single lowercase word, nothing else."
        ) 
        prompt = (
            f"QUESTION: {question}\n\n"
            f"ANSWER: {answer}\n\n"
            "Quality classification:"
        )
 
        try:
            raw = await self.chat(
                system_prompt=system,
                user_prompt=prompt,
                model_override=router_model,
                max_tokens=16,
                temperature=0.0,
            )
            if not raw:
                return "ambiguous"
            token = raw.strip().lower().split()[0]
            if token in ("good", "bad", "ambiguous"):
                return token
            # Fallback: keyword scan
            if "good" in raw.lower():
                return "good"
            if "bad" in raw.lower():
                return "bad"
            return "ambiguous"
        except Exception as exc:
            logger.warning("evaluate() failed ({}), defaulting to ambiguous", exc)
            return "ambiguous"

    async def rewrite_contextual_query(self, history: str, query: str) -> str:
            """
            Dùng LLM để viết lại câu hỏi dựa trên lịch sử hội thoại.
            Giúp biến các câu hỏi như "Nội dung của nó là gì?" thành 
            "Nội dung của văn bản 3799 là gì?".
            """
            from engine.prompt_templates import REWRITE_SYSTEM, REWRITE_USER
            
            s = self._settings
            model = None
            if self.provider == "gemini":
                model = s.GEMINI_ROUTER_MODEL
            elif self.provider == "groq":
                model = s.GROQ_ROUTER_MODEL
            elif self.provider == "openai":
                model = getattr(s, 'OPENAI_ROUTER_MODEL', None) or s.OPENAI_MODEL
            
            response = await self.chat(
                system_prompt=REWRITE_SYSTEM,
                user_prompt=REWRITE_USER.substitute(history=history, query=query),
                model_override=model,
                max_tokens=256,
                temperature=0.1,
            )
            return (response or "").strip() if response else ""

    async def route(self, user_prompt: str) -> str:
        """Convenience method using the fast router model."""
        s = self._settings
        from engine.prompt_templates import INTENT_ROUTER_SYSTEM, INTENT_ROUTER_USER
        router_model = None
        if self.provider == "gemini":
            router_model = s.GEMINI_ROUTER_MODEL
        elif self.provider == "groq":
            router_model = s.GROQ_ROUTER_MODEL
        elif self.provider == "openai":
            router_model = getattr(s, 'OPENAI_ROUTER_MODEL', None) or s.OPENAI_MODEL
        return await self.chat(
            system_prompt=INTENT_ROUTER_SYSTEM,
            user_prompt=INTENT_ROUTER_USER.substitute(query=user_prompt),
            model_override=router_model,
            max_tokens=256,
            temperature=0.1,
        )

    async def hyde(self, query: str) -> str:
        """Generate a hypothetical document for HyDE retrieval."""
        s = self._settings
        from engine.prompt_templates import HYDE_SYSTEM, HYDE_USER
        router_model = None
        if self.provider == "gemini":
            router_model = s.GEMINI_ROUTER_MODEL
        elif self.provider == "groq":
            router_model = s.GROQ_ROUTER_MODEL
        elif self.provider == "openai":
            router_model = getattr(s, 'OPENAI_ROUTER_MODEL', None) or s.OPENAI_MODEL
        return await self.chat(
            system_prompt=HYDE_SYSTEM,
            user_prompt=HYDE_USER.substitute(query=query),
            model_override=router_model,
            max_tokens=400,
            temperature=0.4,
        )

    # ── provider implementations ──────────────────────────────────────────────

    async def _chat_gemini(
        self,
        system: str,
        user: str,
        model: str,
        # max_tokens: int,
        temperature: float,
    ) -> str:
        # SDK mới sử dụng cấu trúc: client.models.generate_content
        # và mặc định hỗ trợ async cực tốt qua .models.generate_content(...)
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            # max_output_tokens=max_tokens,
            temperature=temperature,
        )

        # Method này của google-genai tự động nhận diện môi trường async
        response = self._genai_client.models.generate_content(
            model=model,
            contents=user,
            config=config
        )
        return (response.text or "").strip() if response and response.text else ""

    async def _chat_openai_compat(
        self,
        system: str,
        user: str,
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        response = await self._oai.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        content = response.choices[0].message.content if response and response.choices else None
        return (content or "").strip() if content else ""

    async def _chat_groq(
        self,
        system: str,
        user: str,
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Async wrapper for Groq client (synchronous)."""
        import asyncio
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self._groq_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
        )
        content = response.choices[0].message.content if response and response.choices else None
        return (content or "").strip() if content else ""


    async def ocr_pdf_batch(
        self,
        pdf_file_path: str,
        num_pages: int,
        batch_start_page: int = 1,
    ) -> list[dict]:
        """
        Upload a pre-sliced PDF batch to the LLM, OCR every page, and return
        structured page data.

        Args:
            pdf_file_path:   Path to the temporary batch PDF file on disk.
            num_pages:       Number of pages in this batch.
            batch_start_page: 1-based page number of the first page in the batch.

        Returns:
            List of dicts ordered by page number::

                [
                    {"page": 1, "text": "…", "char_offset": 0},
                    {"page": 2, "text": "…", "char_offset": 512},
                    …
                ]

            Always has exactly *num_pages* entries.  Missing / empty pages get
            ``text=""`` and the correct cumulative *char_offset*.
        """
        if self.provider == "gemini":
            return await self._ocr_pdf_gemini(pdf_file_path, num_pages, batch_start_page)
        elif self.provider in ("openai", "ollama", "chutes"):
            return await self._ocr_pdf_openai_compat(pdf_file_path, num_pages, batch_start_page)
        else:
            logger.warning("ocr_pdf_batch: unsupported provider '{}', returning empty pages", self.provider)
            return self._empty_pages(num_pages, batch_start_page)

    # ── OCR helpers ───────────────────────────────────────────────────────────

    async def _ocr_pdf_gemini(
        self,
        pdf_file_path: str,
        num_pages: int,
        batch_start_page: int,
    ) -> list[dict]:
        """Upload the batch PDF to the Gemini Files API, run OCR, parse JSON."""
        import asyncio
        from google.genai import types
        from engine.prompt_templates import OCR_SYSTEM, OCR_USER

        s = self._settings
        loop = asyncio.get_event_loop()
        end_page = batch_start_page + num_pages - 1

        # ── 1. Upload file ────────────────────────────────────────────────────
        def _upload() -> object:
            with open(pdf_file_path, "rb") as fh:
                return self._genai_client.files.upload(
                    file=fh,
                    config=types.UploadFileConfig(mime_type="application/pdf"),
                )

        uploaded = await loop.run_in_executor(None, _upload)
        logger.debug("Gemini file uploaded: {} (uri={})", pdf_file_path, uploaded.uri)

        # ── 2. Generate OCR content ───────────────────────────────────────────
        try:
            system_prompt = OCR_SYSTEM.replace("$start_page", str(batch_start_page))
            user_prompt = OCR_USER.substitute(
                num_pages=num_pages,
                start_page=batch_start_page,
                end_page=end_page,
            )

            def _generate() -> str:
                response = self._genai_client.models.generate_content(
                    model=s.GEMINI_GENERATOR_MODEL,
                    contents=[
                        types.Part.from_uri(
                            file_uri=uploaded.uri,
                            mime_type="application/pdf",
                        ),
                        user_prompt,
                    ],
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=0.0,
                        max_output_tokens=8192,
                    ),
                )
                return (response.text or "").strip() if response and response.text else ""

            raw_text = await loop.run_in_executor(None, _generate)
            logger.debug("Gemini OCR raw response ({} chars)", len(raw_text))

        finally:
            # ── 3. Delete uploaded file (best-effort) ─────────────────────────
            try:
                await loop.run_in_executor(
                    None,
                    lambda: self._genai_client.files.delete(name=uploaded.name),
                )
            except Exception as exc:
                logger.warning("Failed to delete Gemini upload {}: {}", uploaded.name, exc)

        return self._parse_ocr_response(raw_text, num_pages, batch_start_page)

    async def _ocr_pdf_openai_compat(
        self,
        pdf_file_path: str,
        num_pages: int,
        batch_start_page: int,
    ) -> list[dict]:
        """
        Send the PDF as a base64-encoded data-URI to an OpenAI-compatible endpoint.
        Works with providers that support vision / document inputs (e.g. gpt-4o).
        """
        import base64
        from engine.prompt_templates import OCR_SYSTEM, OCR_USER

        s = self._settings
        end_page = batch_start_page + num_pages - 1

        with open(pdf_file_path, "rb") as fh:
            pdf_b64 = base64.b64encode(fh.read()).decode("utf-8")

        system_prompt = OCR_SYSTEM.replace("$start_page", str(batch_start_page))
        user_prompt = OCR_USER.substitute(
            num_pages=num_pages,
            start_page=batch_start_page,
            end_page=end_page,
        )

        model = {
            "openai": getattr(s, "OPENAI_MODEL", "gpt-4o"),
            "ollama": getattr(s, "OLLAMA_MODEL", "llama3"),
            "chutes": getattr(s, "CHUTES_MODEL", ""),
        }.get(self.provider, "gpt-4o")

        response = await self._oai.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": user_prompt,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:application/pdf;base64,{pdf_b64}",
                            },
                        },
                    ],
                },
            ],
            max_tokens=8192,
            temperature=0.0,
        )
        content = response.choices[0].message.content if response and response.choices else None
        raw_text = (content or "").strip() if content else ""
        return self._parse_ocr_response(raw_text, num_pages, batch_start_page)

    def _parse_ocr_response(
        self,
        raw_text: str,
        num_pages: int,
        batch_start_page: int,
    ) -> list[dict]:
        """
        Parse the LLM OCR JSON response into a flat list of page dicts.

        Expected LLM output::

            {"pages": [{"page": 1, "text": "…"}, …]}

        Falls back gracefully: missing pages get empty text; extra / out-of-order
        entries are tolerated.  Always returns exactly *num_pages* entries.
        """
        parsed = safe_parse_json(raw_text)

        # Support both {"pages": [...]} and bare list responses
        if isinstance(parsed, dict):
            pages_raw: list = parsed.get("pages", [])
        elif isinstance(parsed, list):
            pages_raw = parsed
        else:
            logger.warning("OCR response is neither dict nor list; falling back to empty pages")
            pages_raw = []

        # Index by page number for O(1) lookup
        page_map: dict[int, str] = {}
        for item in pages_raw:
            if isinstance(item, dict):
                pg = item.get("page")
                text = item.get("text", "")
                if isinstance(pg, int) and isinstance(text, str):
                    page_map[pg] = text

        # Build ordered result with cumulative char_offset
        results: list[dict] = []
        offset = 0
        for i in range(num_pages):
            page_num = batch_start_page + i
            text = page_map.get(page_num, "").strip()
            results.append({"page": page_num, "text": text, "char_offset": offset})
            offset += len(text) + 1  # +1 for '\n' separator

        logger.info(
            "OCR parsed: {}/{} pages have content (batch pages {}-{})",
            sum(1 for r in results if r["text"]),
            num_pages,
            batch_start_page,
            batch_start_page + num_pages - 1,
        )
        return results

    @staticmethod
    def _empty_pages(num_pages: int, batch_start_page: int) -> list[dict]:
        """Return a list of empty-text page dicts (used when provider is unsupported)."""
        return [
            {"page": batch_start_page + i, "text": "", "char_offset": 0}
            for i in range(num_pages)
        ]


# ── JSON helpers ─────────────────────────────────────────────────────────────

def safe_parse_json(text: str) -> dict:
    """
    Parse JSON from LLM output that may contain markdown fences.
    Returns empty dict on failure.
    """
    from json_repair import repair_json
    import json
    
    try:
        # repair_json automatically handles fences, missing quotes, trailing commas, 
        # literal newlines, and returns a valid Python dictionary if return_objects=True.
        parsed = repair_json(text, return_objects=True)
        
        # Ensure the result is actually a dict or list
        if isinstance(parsed, (dict, list)):
            return parsed
        return {}
    except Exception as e:
        logger.warning("Failed to parse/repair LLM JSON response: {}", e)
        logger.warning("Full response: {!r}", text)
        return {}

# ── Singleton ─────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_llm_router() -> LLMClient:
    """Return a Gemini client for intent routing and HyDE."""
    return LLMClient()

@lru_cache(maxsize=1)
def get_llm_generator(provider="chutes") -> LLMClient:
    """Return a Chutes LLM client for response generation."""
    return LLMClient(provider=provider)