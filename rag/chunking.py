
"""
Fixed chunking.

Algorithm
---------
1. Receive the extracted text.
2. Divide the text into chunks of a fixed character size.
3. Keep a small overlap between consecutive chunks.
4. Return the list of chunks.
"""

from langchain_text_splitters import CharacterTextSplitter


class FixedChunker:

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
    ):
       # Validate chunk size
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0")

        # Validate chunk overlap
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be between 0 and chunk_size"
            )
          
        self.splitter = CharacterTextSplitter(
            separator=" ",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    def split(self, text: str) -> list[str]:

        if not text or not text.strip():
            return []

        chunks = self.splitter.split_text(text)

        return chunks
