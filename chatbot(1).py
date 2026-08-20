import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("qa_dataset.csv")

# Text preprocessing
def preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\\s]", "", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text

# Preprocess questions
df["clean_question"] = df["question"].apply(preprocess)

# TF-IDF
vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    sublinear_tf=True
)

X = vectorizer.fit_transform(df["clean_question"])

# Final similarity threshold
FINAL_THRESHOLD = 0.48

# Chatbot function
def chatbot(query):
    cleaned_query = preprocess(query)

    query_vector = vectorizer.transform([cleaned_query])

    similarities = cosine_similarity(query_vector, X).flatten()

    best_index = similarities.argmax()
    best_score = similarities[best_index]

    if best_score < FINAL_THRESHOLD:
        return {
            "answer": "Sorry, I don't understand your question.",
            "matched_question": None,
            "similarity_score": round(float(best_score), 4)
        }

    return {
        "answer": df.iloc[best_index]["answer"],
        "matched_question": df.iloc[best_index]["question"],
        "similarity_score": round(float(best_score), 4)
    }

# Interactive chatbot
if __name__ == "__main__":
    print("Domain-Specific Q&A Chatbot")
    print("Type 'exit' to stop.")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("Bot: Goodbye!")
            break

        result = chatbot(user_input)

        print("Bot:", result["answer"])
        print("Matched Question:", result["matched_question"])
        print("Similarity Score:", result["similarity_score"])
        print("-" * 50)
