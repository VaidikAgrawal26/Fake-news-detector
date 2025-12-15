import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from data_loader import load_data, prepare_data

def train_model():
    # 1. Load and split data
    print("Loading data...")
    df = load_data()
    if df is None:
        return
    
    X_train, X_test, y_train, y_test = prepare_data(df)
    
    # 2. Vectorization
    print("Vectorizing text...")
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    tfidf_train = vectorizer.fit_transform(X_train)
    tfidf_test = vectorizer.transform(X_test)
    
    # 3. Model Training
    print("Training model...")
    model = LogisticRegression()
    model.fit(tfidf_train, y_train)
    
    # 4. Evaluation
    print("Evaluating model...")
    y_pred = model.predict(tfidf_test)
    score = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {score*100:.2f}%')
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # 5. Save Model and Vectorizer
    print("Saving artifacts...")
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
        
    print("Model and vectorizer saved successfully.")

if __name__ == "__main__":
    train_model()
