# splitter.py
import re
from typing import List, Tuple, Optional, Dict
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 120

SECTION_RE = re.compile(r'^\s*Section\s+([A-E])\s*:\s*(.+)$', re.IGNORECASE | re.MULTILINE)
ARTICLE_RE = re.compile( r'^\s*Article\s+(\d+)' r'(?:\s*[-–—:]\s*|\s*\n\s*)'r'(.+)$', re.IGNORECASE | re.MULTILINE)
ANNEX_RE   = re.compile(r'^\s*Annex\s+([A-C])\s*[–-]\s*(.+)$', re.IGNORECASE | re.MULTILINE)


def _join_pages_text(pages) -> str:
    return "\n".join(p.page_content for p in pages)

def _find_blocks(text: str) -> List[Tuple[int, int, Dict[str, str]]]:

    blocks: List[Tuple[int, int, Dict[str, str]]] = []

    sections = [(m.start(), m.end(), m.group(1).upper(), m.group(2).strip())
                for m in SECTION_RE.finditer(text)]
    sections.sort(key=lambda x: x[0])

    markers = []
    for m in ARTICLE_RE.finditer(text):
        markers.append((
            m.start(), m.end(),
            {"type": "article",
             "article_number": m.group(1).strip(),
             "article_title": m.group(2).strip()}
        ))
    for m in ANNEX_RE.finditer(text):
        markers.append((
            m.start(), m.end(),
            {"type": "annex",
             "annex": m.group(1).upper(),
             "annex_title": m.group(2).strip()}
        ))
    markers.sort(key=lambda x: x[0])

    if not markers:

        sec_letter, sec_title = _section_for_offset(sections, 0)
        meta = {"type": "document"}
        if sec_letter:
            meta["section"] = sec_letter
            meta["section_title"] = sec_title
        return [(0, len(text), meta)]

    first_marker_start = markers[0][0]
    if first_marker_start > 0:

        pre_meta = {"type": "preamble"}

        sec_letter, sec_title = _section_for_offset(sections, 0)
        if sec_letter:
            pre_meta["section"] = sec_letter
            pre_meta["section_title"] = sec_title
        blocks.append((0, first_marker_start, pre_meta))

    for i, (start, header_end, meta) in enumerate(markers):
        end = markers[i + 1][0] if i + 1 < len(markers) else len(text)
        sec_letter, sec_title = _section_for_offset(sections, start)
        if sec_letter:
            meta["section"] = sec_letter
            meta["section_title"] = sec_title
        blocks.append((start, end, meta))


    for si, (s_start, s_end, s_letter, s_title) in enumerate(sections):

        section_body_start = s_end
        section_body_end = sections[si + 1][0] if si + 1 < len(sections) else len(text)
        if section_body_start >= section_body_end:
            continue


        has_marker_in_section = any(
            (section_body_start <= m_start < section_body_end)
            for (m_start, m_end, _mmeta) in markers
        )
        if not has_marker_in_section:

            overlaps = any(not (section_body_end <= b_start or section_body_start >= b_end)
                           for (b_start, b_end, _bmeta) in blocks)
            if not overlaps:
                blocks.append((
                    section_body_start, section_body_end,
                    {"type": "section_only",
                     "section": s_letter,
                     "section_title": s_title}
                ))


    blocks.sort(key=lambda x: x[0])
    return blocks


def _section_for_offset(sections, pos) -> Tuple[Optional[str], Optional[str]]:
    current = None
    for (s_start, s_end, letter, title) in sections:
        if s_start <= pos:
            current = (letter, title)
        else:
            break
    return current if current else (None, None)

def _paragraph_split_if_needed(text: str, meta: Dict[str, str],
                               chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP) -> List[Document]:

    cleaned = text.strip()
    if len(cleaned) <= chunk_size:
        return [Document(page_content=cleaned, metadata={**meta, "chunk_id": "0"})]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[
            "\n\n",
            r"\n\d+\.\s",
            r"\n\([a-zA-Z]\)\s",
            "\n",
            ". ",
            " "
        ]
    )
    parts = splitter.split_text(cleaned)
    docs = []
    for i, part in enumerate(parts):
        docs.append(Document(page_content=part, metadata={**meta, "chunk_id": str(i)}))
    return docs

def split_document(pages) -> List[Document]:

    full_text = _join_pages_text(pages)
    blocks = _find_blocks(full_text)

    docs: List[Document] = []
    for (start, end, meta) in blocks:
        raw_block = full_text[start:end]

        if meta.get("type") == "article":
            raw_block = re.sub(r'^\s*Article\s+\d+\s*[–-]\s*.+\n?', '', raw_block, flags=re.IGNORECASE)
        elif meta.get("type") == "annex":
            raw_block = re.sub(r'^\s*Annex\s+[A-Z]\s*[–-]\s*.+\n?', '', raw_block, flags=re.IGNORECASE)
        elif meta.get("type") == "section_only":

            raw_block = re.sub(r'^\s*Section\s+[A-E]\s*:\s*.+\n?', '', raw_block, flags=re.IGNORECASE)

        docs.extend(_paragraph_split_if_needed(raw_block, meta))
    return docs
