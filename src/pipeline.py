from embed import MODEL_NAME as EMBEDDING_MODEL_NAME
from clean import run_clean
from chunk import run_chunk
from embed import run_embed
from extract import OUTPUT_PATH as EXTRACT_OUTPUT_PATH
from extract import run_extract
from index import run_index
from split import OUTPUT_PATH as SPLIT_OUTPUT_PATH
from split import run_split


def run_pipeline() -> None:
    run_extract()
    run_clean()
    run_split()
    run_chunk()
    run_embed()
    run_index()

    print("Pipeline finished.")
    print(f"Embedding model: {EMBEDDING_MODEL_NAME}")
    print(f"Artifacts written to: {EXTRACT_OUTPUT_PATH.parent}")


if __name__ == "__main__":
    run_pipeline()
