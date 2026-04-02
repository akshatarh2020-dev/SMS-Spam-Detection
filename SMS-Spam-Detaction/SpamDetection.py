import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st

# Load and preprocess the data
data = pd.read_csv("C:\\Users\\aksha\\OneDrive\\Desktop\\internship-akshata\\spam.csv")  # Load dataset from CSV file

# Standardize category names to consistent labels
data['Category'] = data['Category'].str.lower().replace({'ham': 'Not Spam', 'spam': 'Spam'})

# Remove duplicate rows from the dataset
data.drop_duplicates(inplace=True)

# Separate messages and their labels
mess = data['Message']
cat = data['Category']

# Split the dataset into training and testing sets (80% train, 20% test)
mess_train, mess_test, cat_train, cat_test = train_test_split(mess, cat, test_size=0.2)

# Convert text data to numerical feature vectors using CountVectorizer
cv = CountVectorizer(stop_words='english')  # Remove common stopwords
features = cv.fit_transform(mess_train)     # Fit and transform the training messages

# Create a Multinomial Naive Bayes model instance
model = MultinomialNB()

# Train the model on the training data
model.fit(features, cat_train)

# Define a function to predict if a message is spam or not
def predict(message):
    input_message = cv.transform([message])   # Transform user input into feature vector
    result = model.predict(input_message)     # Predict the class (Spam or Not Spam)
    return result[0]

# Streamlit User Interface
st.header('Spam Detection')  # Title of the web app

# Text input for the user to enter a message
input_mess = st.text_input('Enter Message Here', '')

# Button to trigger prediction
if st.button('Validate'):
    output = predict(input_mess)  # Call the predict function with user input
    st.markdown(f'**Prediction:** {output}')  # Display prediction result
