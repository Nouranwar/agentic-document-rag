from src.config import settings
from src.ingestion.chunker import BaseChunker, FixedSizeChunker
from src.ingestion.cleaner import BaseCleaner, TextCleaner
from src.ingestion.loaders import LoaderFactory
from src.models import ProcessedDocument

class DocumentPipeline:
    def __init__(
        self,
        loader_factory: LoaderFactory | None = None,
        cleaner: BaseCleaner | None = None,
        chunker: BaseChunker | None = None,
    ):
        self.loader_factory = loader_factory or LoaderFactory()
        self.cleaner = cleaner or TextCleaner()
        self.chunker = chunker or FixedSizeChunker(settings.chunk_size, settings.chunk_overlap)

    def process(self, file_path: str) -> ProcessedDocument:
        document = self.loader_factory.load(file_path)
        document = self.cleaner.clean(document)
        chunks = self.chunker.chunk(document)
        return ProcessedDocument(document=document, chunks=chunks)