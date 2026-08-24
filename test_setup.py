from dotenv import load_dotenv
import os, sys

load_dotenv()
print(f"Python: {sys.version}")

# 1. NetworkX + small-world graph
import networkx as nx
G = nx.watts_strogatz_graph(n=8, k=2, p=0.3, seed=42)
assert G.number_of_nodes() == 8
print(f"[OK] networkx — SW graph: {G.number_of_nodes()} nodes, "
      f"clustering={nx.average_clustering(G):.2f}, "
      f"path_len={nx.average_shortest_path_length(G):.2f}")

# 2. Sentence transformer
from sentence_transformers import SentenceTransformer
embedder = SentenceTransformer('all-MiniLM-L6-v2')
vecs = embedder.encode(["The answer is 42", "The answer is 42"])
from numpy.linalg import norm
import numpy as np
sim = np.dot(vecs[0], vecs[1]) / (norm(vecs[0]) * norm(vecs[1]))
assert sim > 0.99
print(f"[OK] sentence-transformers — cosine sim of identical sentences: {sim:.4f}")

# 3. API key
key = os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")
print(f"[OK] API key: {'found' if key else 'MISSING — add to .env'}")

# 4. Quick live API call
from openai import OpenAI
if os.getenv("GROQ_API_KEY"):
    c = OpenAI(api_key=os.getenv("GROQ_API_KEY"),
               base_url="https://api.groq.com/openai/v1")
    model = "llama-3.1-8b-instant"
else:
    c = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    model = "gpt-4o-mini"

resp = c.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Reply with just the word: ready"}],
    max_tokens=5
)
reply = resp.choices[0].message.content.strip().lower()
print(f"[OK] LLM API — model replied: '{reply}'")

print("\nAll checks passed. Ready for Step 2.")