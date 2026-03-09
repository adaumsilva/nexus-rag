"""
Text Splitter Factory

Returns a pre-configured ``RecursiveCharacterTextSplitter`` optimised for
enterprise documents (PDFs and Markdown).

Tuning rationale
----------------
- ``chunk_size=800``   — fits within typical context windows; large enough for
                         self-contained paragraphs.
- ``chunk_overlap=120`` — ~15% overlap ensures that sentences split across
                          chunk boundaries still appear in at least one chunk.
- Separators are ordered from coarsest to finest so the splitter prefers
  natural document boundaries (headers, paragraphs) before resorting to
  character-level splitting.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

_CHUNK_SIZE = 800
_CHUNK_OVERLAP = 120

# Coarse → fine separator hierarchy
_SEPARATORS = [
    "\n## ",   # Markdown H2
    "\n### ",  # Markdown H3
    "\n\n",    # Paragraph break
    "\n",      # Line break
    ". ",      # Sentence boundary
    " ",       # Word boundary
    "",        # Character-level fallback
]


def build_splitter(
    chunk_size: int = _CHUNK_SIZE,
    chunk_overlap: int = _CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """
    Construct and return a ``RecursiveCharacterTextSplitter``.

    Parameters
    ----------
    chunk_size : int
        Target character length of each chunk.
    chunk_overlap : int
        Number of overlapping characters between consecutive chunks.

    Returns
    -------
    RecursiveCharacterTextSplitter
        Ready-to-use splitter instance.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=_SEPARATORS,
        length_function=len,
        is_separator_regex=False,
    )
