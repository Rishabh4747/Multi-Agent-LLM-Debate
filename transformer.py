from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
print("Model ready:", model.get_sentence_embedding_dimension(), "dimensions")