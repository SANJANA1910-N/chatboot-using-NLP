from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import string

qa_pairs = {
    "hello": "Hello! How can I help you?",
    "hi": "Hi there! What can I do for you?",
    "how are you": "I'm doing great. Thanks for asking!",
    "what is your name": "I am an NLP-based chatbot.",
    "what can you do": "I can answer basic questions using NLP.",
    "bye": "Goodbye! Have a nice day.",
    "thanks": "You're welcome!",
    "help me": "Sure! Tell me what you need help with."
}

questions = list(qa_pairs.keys())

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

processed_questions = [preprocess(q) for q in questions]

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(processed_questions)

def chatbot_response(user_input):
    user_input = preprocess(user_input)

    if user_input.strip() == "":
        return "Please enter some text."

    user_vector = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vector, question_vectors)

    if similarity.max() < 0.15:
        return "Sorry, I didn't understand. Can you rephrase?"

    index = similarity.argmax()
    return qa_pairs[questions[index]]

print("NLP Chatbot: Type 'bye' to exit")

while True:
    user = input("You: ")
    if user.lower() == "bye":
        print("Chatbot: Goodbye! have a nice day!")
        break
    print("Chatbot:", chatbot_response(user))