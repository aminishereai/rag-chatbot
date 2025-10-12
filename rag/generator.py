
# from transformers import AutoTokenizer
# tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")

def generate_answer(prompt : str , generator_pipeline , max_new_tokens : int = 100):
    try:
        # tokens = tokenizer(prompt, truncation=True, max_length=512)
        # prompt = tokenizer.decode(tokens["input_ids"])
        response = generator_pipeline(prompt , max_new_tokens = max_new_tokens)
        return response[0]['generated_text']
    except Exception as e:
        print(f"Error generating response {e}")
        
