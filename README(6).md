# Task 15 - Domain-Specific Q&A Chatbot

## Objective

This project implements a domain-specific retrieval-based Q&A chatbot using TF-IDF vectorization and cosine similarity.

## Features

- 50 domain-specific Q&A pairs
- Text preprocessing
- TF-IDF vectorization
- Unigram and bigram features
- Cosine similarity matching
- Similarity threshold
- Best-question retrieval
- Interactive chatbot
- Handles unknown/out-of-domain questions

## How It Works

1. User enters a question.
2. The question is cleaned using text preprocessing.
3. TF-IDF converts the question into numerical features.
4. Cosine similarity compares the query with the stored questions.
5. The most similar question is selected.
6. If similarity is below the threshold, the chatbot returns an unknown response.

## Technical Results

- Dataset size: 50 Q&A pairs
- TF-IDF features: 154
- Similarity matrix: 50 x 50
- N-grams: Unigrams and bigrams
- Final similarity threshold: 0.48

## Example

User: What is AI?

Bot: AI stands for Artificial Intelligence and enables computers to perform intelligent tasks.

User: Explain Python

Bot: Python is a high-level programming language known for its simple and readable syntax.

User: Tell me a joke

Bot: Sorry, I don't understand your question.

## Important Limitation

This is a retrieval-based chatbot. It does not generate new answers using a generative AI model. It retrieves the answer associated with the most similar question in the dataset.

## Technologies

- Python
- Pandas
- Scikit-learn
- TF-IDF
- Cosine Similarity
- Regular Expressions

## Files

- qa_dataset.csv
- chatbot.py
- README.md
- requirements.txt
- Project_15_Domain_Specific_QA_Chatbot.ipynb
