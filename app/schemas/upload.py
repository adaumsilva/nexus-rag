"""
Pydantic schemas for the /upload endpoint.
"""

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Response returned after a successful document ingestion."""

    filename: str = Field(..., description="Original filename of the uploaded document.")
    chunks_indexed: int = Field(
        ..., description="Number of text chunks added to the vector store."
    )
    message: str = Field(default="Document ingested successfully.")
