from __future__ import annotations

from finrag.models import Chunk, Document


class TextChunker:
    """Token-window chunker with overlap for retrieval context preservation."""

    def __init__(self, chunk_size: int = 180, overlap: int = 40) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be non-negative and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for document in documents:
            tokens = document.text.split()
            if not tokens:
                continue

            start = 0
            chunk_index = 0
            while start < len(tokens):
                end = min(start + self.chunk_size, len(tokens))
                text = " ".join(tokens[start:end])
                chunks.append(
                    Chunk(
                        id=f"{document.id}:{chunk_index}",
                        document_id=document.id,
                        text=text,
                        metadata={
                            **document.metadata,
                            "chunk_index": chunk_index,
                            "token_start": start,
                            "token_end": end,
                        },
                    )
                )
                if end == len(tokens):
                    break
                start = end - self.overlap
                chunk_index += 1
        return chunks
