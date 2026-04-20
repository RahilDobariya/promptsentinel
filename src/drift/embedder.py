# embedder.py
# handles converting text into vectors using sentence-transformers
# I chose all-MiniLM-L6-v2 because it's small and fast but still pretty accurate
# a bigger model would be more accurate but way too slow for real-time use

import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"
EMBED_DIM = 384   # this model always outputs 384-dimensional vectors

# keep the model loaded in memory so we don't reload it on every call
# loading takes a few seconds so we only want to do it once
_loaded_model = None


def get_model():
    global _loaded_model
    if _loaded_model is None:
        print(f"[embedder] Loading sentence transformer model: {MODEL_NAME}")
        from sentence_transformers import SentenceTransformer
        _loaded_model = SentenceTransformer(MODEL_NAME)
        print("[embedder] Model loaded OK")
    return _loaded_model


def embed(texts):
    # converts a list of strings into embedding vectors
    # returns a numpy array of shape (N, 384)
    # Added input cleaning because empty strings were causing 0.0 similarity scores
    # which made the drift detector go crazy on the first few calls

    if not texts:
        return np.empty((0, EMBED_DIM), dtype=float)

    # clean the inputs - replace empty/None with a placeholder
    cleaned = []
    for t in texts:
        if isinstance(t, str) and t.strip():
            cleaned.append(t.strip())
        else:
            # can't embed an empty string, use placeholder instead
            cleaned.append("[empty]")

    model = get_model()
    vectors = model.encode(cleaned, convert_to_numpy=True, show_progress_bar=False)
    return vectors.astype(float)


def cosine_similarity(vecA, vecB):
    # standard cosine similarity formula
    # returns 0.0 if either vector is all zeros to avoid division by zero crash
    normA = np.linalg.norm(vecA)
    normB = np.linalg.norm(vecB)
    if normA == 0 or normB == 0:
        return 0.0
    return float(np.dot(vecA, vecB) / (normA * normB))


def mean_cosine_to_baseline(new_vec, baseline_matrix):
    # compares a new embedding against all the baseline embeddings
    # returns the average similarity score
    # returns 1.0 if no baseline yet (first call, assume it's fine)

    if baseline_matrix.shape[0] == 0:
        return 1.0   # no baseline yet, treat as perfect similarity

    scores = []
    for baseline_vec in baseline_matrix:
        sim = cosine_similarity(new_vec, baseline_vec)
        scores.append(sim)

    avg = float(np.mean(scores))
    return avg
