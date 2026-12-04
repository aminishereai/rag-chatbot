def generate_answer(prompt: str, generator_pipeline, max_new_tokens: int = 256) -> str:
    """Run the Hugging Face text2text pipeline on a prompt and return the generated text."""
    try:
        response = generator_pipeline(prompt, max_new_tokens=max_new_tokens, truncation=True)
        return response[0]["generated_text"]
    except Exception as e:  # keep the chat loop alive on a bad generation
        return f"⚠️ Error generating response: {e}"
