from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from retrieve import MAX_CONTEXT_DISTANCE, TOP_K, format_results, retrieve_chunks


MODEL_NAME = "google/flan-t5-base"
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 400
MAX_CONTEXT_DISTANCE = 1.35
CHAT_TOP_K = 1


def build_prompt(question: str, retrieved_chunks: list[dict]) -> str:
    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk["metadata"]
        context_parts.append(
            "\n".join(
                [
                    f"Context {index}",
                    f"Section: {metadata['section_title']}",
                    f"Pages: {metadata['page_numbers']}",
                    chunk["text"],
                ]
            )
        )

    context = "\n\n".join(context_parts)

    return "\n\n".join(
        [
            "Answer the user's question using only the provided context.",
            "If the answer is not clearly supported by the context, say that the answer was not found in the retrieved context.",
            "Write the answer in as many sentences as needed to answer thoroughly.",
            "When the context contains a list or policy conditions, include those details in the answer rather than compressing them into a very short summary.",
            context,
            f"Question: {question}",
            "Answer:",
        ]
    )


def generate_answer(question: str, tokenizer, model) -> tuple[str, list[dict]]:
    retrieved_chunks = format_results(
        retrieve_chunks(question, top_k=CHAT_TOP_K),
        max_distance=MAX_CONTEXT_DISTANCE,
    )

    if not retrieved_chunks:
        return "I could not find a sufficiently relevant passage in the retrieved context.", []

    prompt = build_prompt(question, retrieved_chunks)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_TOKENS,
    )
    output_ids = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
    )
    answer = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    return answer, retrieved_chunks


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    print("\n-----------------------------------------------\nRAG chat ready. Type 'exit' or 'quit' to stop.")

    while True:
        question = input("\nQuestion: ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        answer, retrieved_chunks = generate_answer(question, tokenizer, model)
        print(f"\nAnswer:\n{answer}")

        if retrieved_chunks:
            print("\nSource:")
            seen_sources = set()
            for chunk in retrieved_chunks:
                metadata = chunk["metadata"]
                source_label = f"{metadata['section_title']} (pages {metadata['page_numbers']})"
                if source_label in seen_sources:
                    continue
                seen_sources.add(source_label)
                print(f"{source_label}\n-----------------------------------------------\n")
