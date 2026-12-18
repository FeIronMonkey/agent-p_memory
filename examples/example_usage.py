

from memory_manager import MemoryManager


def main() -> None:
    memory = MemoryManager(collection_name="agent_memory")
    doc_id = memory.add_memory(
        content="# Example\n\nThis is a sample memory.",
        title="Example Memory",
        tags=["example", "demo"],
        doc_type="knowledge",
    )
    print(f"Added: {doc_id}")

    results = memory.search_memory("sample memory", n_results=3)
    for result in results:
        title = result["metadata"].get("title", "")
        print(f"{result['similarity'] * 100:.1f}% {title}")

    memory.close()


if __name__ == "__main__":
    main()
