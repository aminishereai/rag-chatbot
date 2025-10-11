from sentence_transformers import SentenceTransformer


class EmbeddingManager:
    def __init__(self , model_name : str = 'all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
    
    def embedder(self , chunks):
        try:
            chunks = [doc.page_content for doc in chunks]
            embed = self.model.encode(chunks , show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True)
            return embed
        except Exception as e:
            print(f'Error embedding Chunks  {e}')

    
