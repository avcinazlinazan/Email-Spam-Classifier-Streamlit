✉️ Email Spam Classification Application
This repository contains a Streamlit-based web application that classifies email texts as either "spam" or "ham" (legitimate) using a Machine Learning model. The application provides an interactive interface for real-time predictions and visualizes key model performance metrics.

🚀 Features
Interactive Web Interface: User-friendly Streamlit application to input email text and get instant predictions.

Spam/Ham Prediction: Classifies emails with a confidence score.

Text Preprocessing: Includes steps like lowercasing, punctuation removal, stop word elimination, and lemmatization.

TF-IDF Vectorization: Transforms text data into numerical features for the model.

Naive Bayes Classifier: Utilizes a Multinomial Naive Bayes model for robust classification.

Model Performance Visualization: Displays:

Dataset Class Distribution (Ham vs. Spam)

Classification Report (Precision, Recall, F1-Score)

Confusion Matrix

Receiver Operating Characteristic (ROC) Curve with AUC Score

🛠️ Technologies Used
Python

Streamlit - For building the interactive web application.

Scikit-learn - For machine learning algorithms (TF-IDF, Naive Bayes, metrics).

NLTK (Natural Language Toolkit) - For natural language processing tasks (stopwords, lemmatization).

Pandas - For data manipulation and analysis.

Matplotlib & Seaborn - For data visualization.

re (Regex) - For text cleaning.

⚙️ Installation and Setup
Follow these steps to set up and run the application locally:

Clone the repository:

Bash

git clone https://github.com/YourGitHubUsername/your-repo-name.git
cd your-repo-name
(Replace YourGitHubUsername and your-repo-name with your actual GitHub username and repository name.)

Create a virtual environment (recommended):

Bash

python -m venv env
Activate the virtual environment:

Windows:

Bash

.\env\Scripts\activate
macOS / Linux:

Bash

source env/bin/activate
Install the required dependencies:

Bash

pip install -r requirements.txt
(If you don't have requirements.txt yet, create one by running pip freeze > requirements.txt after installing all libraries manually or just list them directly: pip install streamlit pandas scikit-learn nltk matplotlib seaborn)

Download NLTK Data:
The application requires NLTK's stopwords and wordnet corpora. You can either uncomment and run the nltk.download() lines in Spam_Classifier_App.py once, or run them manually from a Python interpreter:

Python

import nltk
nltk.download('stopwords')
nltk.download('wordnet')
Prepare the Dataset:

Download an email spam dataset (e.g., spam.csv or similar, commonly found on Kaggle).

Place the spam.csv file in the root directory of this project (the same folder as Spam_Classifier_App.py).

Crucially, verify and adjust the column names in Spam_Classifier_App.py:
Open Spam_Classifier_App.py and navigate to the load_and_train_model() function. Ensure the pd.read_csv() line and the subsequent column selection/renaming (df.iloc[:, [0, 1]] and df.columns = ['label', 'text'] or custom mapping for Category/Message etc.) correctly match the column headers of your downloaded CSV file. (Refer to the Python script's comments for examples).

🏃 Running the Application
Once all dependencies are installed and the dataset is in place, run the Streamlit application from your activated virtual environment:

Bash

streamlit run Spam_Classifier_App.py
This command will open the application in your default web browser (usually at http://localhost:8501).

📈 Model Performance
The trained model demonstrates strong performance in distinguishing spam from ham emails:

AUC Score: Achieved an impressive 0.98 AUC on the ROC curve, indicating excellent discriminatory power.

Confidence: Successfully classifies spam emails with over 94% confidence and legitimate emails with over 97% confidence.

Metrics: Detailed Classification Report (Precision, Recall, F1-Score) and Confusion Matrix are displayed within the application.

(You might want to add specific numbers from your classification_report output here if you like, for Ham and Spam precision/recall/f1-score)

🤝 Contributing
Feel free to fork this repository, open issues, or submit pull requests to improve the application.

📝 License
This project is open-source and available under the MIT License. (It's good practice to add a LICENSE file to your repo)