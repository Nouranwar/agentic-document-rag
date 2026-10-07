from pathlib import Path


PROJECT_NAME = "agentic-document-rag-system"

FOLDERS = [
    "src/api",
    "src/config"
    "src/pipeline",
    "src/retrieval",
    "src/embeddings"
    "src/agents",
    "src/evaluation",
    "src/database",
    "src/utils",
    "data/raw",
    "data/processed",
    "docs",
    "logs",
    "tests",
    "scripts",
]


def create_project_structure():
    root = Path(PROJECT_NAME)

    for folder in FOLDERS:
        path = root / folder
        path.mkdir(parents=True, exist_ok=True)
        (path / ".gitkeep").touch()

    print(f"Project structure created successfully at:")
    print(root.resolve())


if __name__ == "__main__":
    create_project_structure()