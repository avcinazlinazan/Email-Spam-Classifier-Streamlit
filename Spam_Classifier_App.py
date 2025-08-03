import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report, accuracy_score
from sklearn.model_selection import train_test_split

# --- NLTK Resource Downloads (Run Once) ---
# Uncomment and run these lines the first time you run the app.
# If you have already downloaded them, you can keep them commented out.
# try:
#     nltk.data.find('corpora/stopwords')
# except nltk.downloader.DownloadError:
#     nltk.download('stopwords')
# try:
#     nltk.data.find('corpora/wordnet')
# except nltk.downloader.DownloadError:
#     nltk.download('wordnet')

# --- Text Preprocessing Functions ---
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """Cleans and tokenizes text data."""
    text = text.lower() # Convert to lowercase
    text = re.sub(r'[^a-z\s]', '', text) # Remove non-alphabetic characters and extra spaces
    words = text.split() # Tokenize (split into words)
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words] # Remove stop words & lemmatize
    return ' '.join(words)

# --- Model Training and Data Loading Function ---
@st.cache_resource
def load_and_train_model():
    """Loads data, preprocesses, trains the TF-IDF vectorizer and Naive Bayes model."""
    try:
        # 1. Load Data
        # Replace 'spam.csv' with your actual file name if different.
        # Try 'latin-1' first, if errors persist, try 'utf-8'.
        df = pd.read_csv('spam.csv', encoding='latin-1')

        # --- DİKKAT: BURAYI KENDİ VERİ SETİNİZİN SÜTUN ADLARINA GÖRE GÜNCELLEYİN ---
        # Önceki adımda 'check_columns.py' ile bulduğunuz sütun adlarını buraya yazın.
        # Örneğin, eğer sütun adlarınız ['v1', 'v2'] ise:
        # df = df[['v1', 'v2']]
        # df.columns = ['label', 'text']

        # Örneğin, eğer sütun adlarınız ['class', 'sms'] ise:
        # df = df[['class', 'sms']]
        # df.columns = ['label', 'text']

        # Örneğin, eğer sütun adlarınız ['Category', 'Message'] ise (önceki varsayımımız):
        # df = df[['Category', 'Message']]
        # df.columns = ['label', 'text']

        # **En güvenli yöntem, sütunları yeniden adlandırmaktır:**
        # Varsayalım ki ilk sütun etiketi (spam/ham) ve ikinci sütun mesaj metni.
        # Bunları doğrudan 'label' ve 'text' olarak yeniden adlandırabiliriz.
        # df.columns = ['label', 'text'] # Eğer dosyanızda başlık satırı yoksa (header=None) ve iki sütun varsa bu işe yarar.
        
        # Genel bir yaklaşım: Sütun adlarınız ne olursa olsun, ilk iki sütunu kullanıp yeniden adlandırın.
        # Bu, en yaygın spam CSV formatları için çalışır.
        if len(df.columns) >= 2:
            df = df.iloc[:, [0, 1]] # İlk iki sütunu seç
            df.columns = ['label', 'text'] # Bunları 'label' ve 'text' olarak adlandır
        else:
            st.error("Dataset needs at least two columns: one for label and one for text.")
            st.stop()


        # Map labels to numeric (0 for ham, 1 for spam)
        # Adjust mapping if your labels are different (e.g., 'not spam' vs 'spam')
        # Check what values are in df['label'] using df['label'].unique() in check_columns.py
        if df['label'].dtype == 'object': # Check if labels are strings
            df['label'] = df['label'].map({'ham': 0, 'spam': 1})
        # If labels are already numbers (0, 1), this line will do nothing or raise an error if mixed types.
        # You might need to add a condition: else if df['label'].unique() contains numbers...

    except FileNotFoundError:
        st.error("Dataset not found. Please ensure your CSV file (e.g., 'spam.csv') is in the same directory as the app "
                 "and update the code's file name/column mapping if needed.")
        st.stop() # Stop the application

    # Text Preprocessing
    df['processed_text'] = df['text'].apply(preprocess_text)

    # Feature Engineering (TF-IDF)
    tfidf_vectorizer = TfidfVectorizer(max_features=5000)
    X = tfidf_vectorizer.fit_transform(df['processed_text'])
    y = df['label']

    # Train the model on the full dataset for the app's prediction functionality
    model = MultinomialNB()
    model.fit(X, y)

    return model, tfidf_vectorizer, df

# Modeli ve vektörleyiciyi yükle/eğit (uygulama başladığında bir kez)
model, tfidf_vectorizer, df_full = load_and_train_model()

# --- Streamlit Application Interface ---
st.set_page_config(page_title="Email Spam Classifier", layout="centered")

st.title("✉️ Email Spam Classifier")
st.markdown("Predict whether an email is spam or ham using a Naive Bayes algorithm.")

# User text input
st.header("Enter Email Text")
email_text = st.text_area("Please paste or type your email here:", height=200)

if st.button("Classify"):
    if email_text:
        # Preprocess input text
        processed_input = preprocess_text(email_text)
        # Transform input to TF-IDF vector
        input_vector = tfidf_vectorizer.transform([processed_input])

        # Make prediction
        prediction = model.predict(input_vector)[0]
        prediction_proba = model.predict_proba(input_vector)[0] # [proba_ham, proba_spam]

        st.subheader("Prediction Result:")
        if prediction == 1: # If the model predicts spam (label 1)
            st.error(f"This is a **SPAM** email! (Confidence: {prediction_proba[1]*100:.2f}%)")
        else: # If the model predicts ham (label 0)
            st.success(f"This is a **HAM** (legitimate) email. (Confidence: {prediction_proba[0]*100:.2f}%)")

        st.markdown("---")
        st.subheader("Why This Prediction?")
        st.info("The Naive Bayes algorithm classifies emails based on the probabilities of words being associated with spam or ham emails. The model analyzes the content of the text to see if certain words increase its likelihood of being spam.")

    else:
        st.warning("Please enter some text to classify.")

st.markdown("---")

# --- Model Performance Metrics and Visualizations ---
st.header("Model Performance Analysis")
st.write("Overall performance metrics and visualizations for the trained model:")

# 1. Class Distribution Visualization
st.subheader("Dataset Class Distribution")
fig_dist, ax_dist = plt.subplots(figsize=(7, 5))
sns.countplot(x='label', data=df_full, ax=ax_dist)
ax_dist.set_title('Distribution of Email Classes (0: Ham, 1: Spam)')
ax_dist.set_xlabel('Email Class')
ax_dist.set_ylabel('Count')
ax_dist.set_xticks([0, 1])
ax_dist.set_xticklabels(['Ham', 'Spam'])
ax_dist.grid(axis='y', linestyle='--', alpha=0.7)
st.pyplot(fig_dist)
st.markdown("This graph shows the distribution of 'Ham' and 'Spam' emails in our dataset. As can be seen, our dataset is quite imbalanced (Ham emails are far more numerous than Spam).")

# Calculate model performance on a dedicated test set for reporting purposes
X_eval = tfidf_vectorizer.transform(df_full['processed_text'])
y_eval = df_full['label']
X_train_eval, X_test_eval, y_train_eval, y_test_eval = train_test_split(
    X_eval,
    y_eval,
    test_size=0.2, random_state=42, stratify=y_eval # Stratify maintains class proportions
)
eval_model = MultinomialNB()
eval_model.fit(X_train_eval, y_train_eval)
y_pred_eval = eval_model.predict(X_test_eval)
y_proba_eval = eval_model.predict_proba(X_test_eval)[:, 1]

st.subheader("Model Classification Report")
accuracy = accuracy_score(y_test_eval, y_pred_eval)
report = classification_report(y_test_eval, y_pred_eval, output_dict=True)

st.write(f"**Accuracy:** `{accuracy:.4f}`")

st.markdown("**Precision, Recall, F1-Score:**")
report_df = pd.DataFrame(report).transpose().round(2)
st.dataframe(report_df)

st.markdown("This report details key metrics such as precision, recall, and F1-score for each class (Ham and Spam).")

# 2. Confusion Matrix Heatmap
st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test_eval, y_pred_eval)
fig_cm, ax_cm = plt.subplots(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
            xticklabels=['Predicted Ham', 'Predicted Spam'],
            yticklabels=['Actual Ham', 'Actual Spam'])
ax_cm.set_title('Confusion Matrix')
ax_cm.set_ylabel('Actual Label')
ax_cm.set_xlabel('Predicted Label')
st.pyplot(fig_cm)
st.markdown("The confusion matrix shows the model's correct and incorrect classifications. Particularly, the value in the `[0, 1]` cell (False Positives) indicates how many 'Ham' emails were wrongly classified as 'Spam'.")


# 3. ROC Curve and AUC Score
st.subheader("ROC Curve and AUC Score")
fpr, tpr, thresholds = roc_curve(y_test_eval, y_proba_eval)
roc_auc = auc(fpr, tpr)

fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
ax_roc.plot(fpr, tpr, color='darkorange', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
ax_roc.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
ax_roc.set_xlim([0.0, 1.0])
ax_roc.set_ylim([0.0, 1.05])
ax_roc.set_xlabel('False Positive Rate')
ax_roc.set_ylabel('True Positive Rate')
ax_roc.set_title('Receiver Operating Characteristic (ROC) Curve')
ax_roc.legend(loc="lower right")
ax_roc.grid(linestyle='--', alpha=0.7)
st.pyplot(fig_roc)
st.write(f"**ROC AUC Score:** `{roc_auc:.4f}`")
st.markdown("The ROC curve visualizes your model's performance at various thresholds. A high AUC score (close to 1) indicates that the model is very good at distinguishing between spam and ham emails.")

st.markdown("---")
st.markdown("Application Developed by: Nazlı Nazan Avcı")
st.markdown("For project GitHub repository or more information: https://github.com/avcinazlinazan/Email-Spam-Classifier-Streamlit.git")