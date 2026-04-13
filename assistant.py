import numpy as np
import datetime
import textwrap

# -----------------------------
# 1. Intents / knowledge base
# -----------------------------
INTENTS = [
    {
        "tag": "greeting",
        "patterns": [
            "hi", "hello", "hey", "good morning", "good evening",
            "what's up", "yo"
        ],
        "responses": [
            "Hey, what are you working on today?",
            "Hi there—what do you need?",
            "Hello. What can I help you think through?"
        ],
    },
    {
        "tag": "time",
        "patterns": [
            "what time is it", "current time", "tell me the time",
            "time now", "what's the time"
        ],
        "responses": [
            "Right now it's {time}.",
            "It's {time} at the moment.",
        ],
    },
    {
        "tag": "date",
        "patterns": [
            "what's the date", "today's date", "what day is it",
            "current date"
        ],
        "responses": [
            "Today is {date}.",
            "It's {date} today.",
        ],
    },
    {
        "tag": "focus",
        "patterns": [
            "help me focus", "keep me on track", "i'm distracted",
            "i can't focus", "stay productive"
        ],
        "responses": [
            "Name one thing you want done in the next 25 minutes.",
            "Let's pick a single task. What's the next concrete step?",
        ],
    },
    {
        "tag": "motivation",
        "patterns": [
            "i feel stuck", "i'm tired", "i'm unmotivated",
            "give me motivation", "pep talk"
        ],
        "responses": [
            "You don't need to feel motivated—you just need to take the smallest next step.",
            "Pick a task so small it feels almost silly. Then do just that.",
        ],
    },
    {
        "tag": "fallback",
        "patterns": [],
        "responses": [
            "I'm not sure yet, but tell me more.",
            "I don't fully get it—can you rephrase that?",
            "Interesting. Say it a different way for me.",
        ],
    },
]

# -----------------------------
# 2. Text preprocessing
# -----------------------------
def normalize(text: str) -> str:
    text = text.lower()
    # very light normalization
    for ch in [",", ".", "?", "!", ":", ";", "(", ")", "\"", "'"]:
        text = text.replace(ch, " ")
    text = " ".join(text.split())
    return text

def tokenize(text: str):
    return normalize(text).split()

# -----------------------------
# 3. Build vocabulary
# -----------------------------
def build_vocabulary(intents):
    vocab = set()
    for intent in intents:
        for pattern in intent["patterns"]:
            for token in tokenize(pattern):
                vocab.add(token)
    vocab = sorted(list(vocab))
    return vocab

VOCAB = build_vocabulary(INTENTS)
WORD_INDEX = {w: i for i, w in enumerate(VOCAB)}

# -----------------------------
# 4. Vectorization
# -----------------------------
def sentence_to_vector(sentence: str) -> np.ndarray:
    vec = np.zeros(len(VOCAB), dtype=float)
    for token in tokenize(sentence):
        if token in WORD_INDEX:
            vec[WORD_INDEX[token]] += 1.0
    # normalize length to avoid bias toward longer sentences
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec

# Precompute pattern vectors for each intent
PATTERN_VECTORS = []
for intent in INTENTS:
    vectors = []
    for pattern in intent["patterns"]:
        vectors.append(sentence_to_vector(pattern))
    if vectors:
        PATTERN_VECTORS.append((intent, np.stack(vectors, axis=0)))
    else:
        PATTERN_VECTORS.append((intent, None))

# -----------------------------
# 5. Inference: find best intent
# -----------------------------
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    # assumes a and b are already normalized
    return float(np.dot(a, b))

def predict_intent(user_text: str, threshold: float = 0.25):
    user_vec = sentence_to_vector(user_text)
    if np.linalg.norm(user_vec) == 0:
        return get_intent_by_tag("fallback")

    best_intent = None
    best_score = -1.0

    for intent, pattern_matrix in PATTERN_VECTORS:
        if pattern_matrix is None or pattern_matrix.size == 0:
            continue
        # cosine similarity with each pattern
        sims = pattern_matrix @ user_vec
        score = float(np.max(sims))
        if score > best_score:
            best_score = score
            best_intent = intent

    if best_intent is None or best_score < threshold:
        return get_intent_by_tag("fallback")
    return best_intent

def get_intent_by_tag(tag: str):
    for intent in INTENTS:
        if intent["tag"] == tag:
            return intent
    return INTENTS[-1]  # fallback

# -----------------------------
# 6. Response generation
# -----------------------------
rng = np.random.default_rng()

def format_response(intent, user_text: str) -> str:
    resp = rng.choice(intent["responses"])
    now = datetime.datetime.now()
    if "{time}" in resp:
        resp = resp.replace("{time}", now.strftime("%H:%M"))
    if "{date}" in resp:
        resp = resp.replace("{date}", now.strftime("%Y-%m-%d (%A)"))
    return resp

# -----------------------------
# 7. Main loop
# -----------------------------
BANNER = textwrap.dedent("""
    ================================
      Minimal NumPy Personal Assistant
    ================================
    Type your message and press Enter.
    Type 'quit' or 'exit' to stop.
""")

def main():
    print(BANNER)
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAssistant: Catch you later.")
            break

        if user.lower() in ("quit", "exit"):
            print("Assistant: Okay, stopping here. Get something meaningful done next.")
            break

        if not user:
            continue

        intent = predict_intent(user)
        reply = format_response(intent, user)
        print(f"Assistant: {reply}")

if __name__ == "__main__":
    main()