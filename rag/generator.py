from transformers import pipeline

def generate_answer(prompt : str , model_name : str ="google/flan-t5-base" , max_new_tokens : int = 100):
    try:
        generator = pipeline('text2text-generation' , model_name = model_name)
        response = generator(prompt , max_new_tokens = max_new_tokens)
        return response[0]['generated_text']
    except Exception as e:
        print(f"Error generating response {e}")
        
