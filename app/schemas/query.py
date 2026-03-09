"""
Pydantic schemas for the /query endpoint.
"""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Incoming chat query payload."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's natural-language question.",
        examples=["What is our remote-work reimbursement policy?"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of context chunks to surface.",
    )


class QueryResponse(BaseModel):
    """Structured response returned by the /query endpoint."""

    answer: str = Field(..., description="LLM-generated answer.")
    route: str = Field(
        ...,
        description="Pipeline path taken: 'retrieval' or 'general'.",
    )
    sources: list[str] = Field(
        default_factory=list,
        description="Source document identifiers used to generate the answer.",
    )
