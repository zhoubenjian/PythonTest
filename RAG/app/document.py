from typing import TypedDict
from page import Page


class Document(TypedDict):
    doc_id: str
    doc_name: str
    path: str
    pages: list[Page]
    page_count: int

