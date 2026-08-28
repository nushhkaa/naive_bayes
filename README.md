# Sentiment Analysis with Custom Multinomial Naive Bayes

## Project Description
This project demonstrates sentiment analysis on movie reviews using a custom implementation of the Multinomial Naive Bayes algorithm. The model aims to classify movie reviews as either **positive** or **negative**. 

The core of the project is written in a Jupyter Notebook (`CODE_AI_NAIVE_BAYES.ipynb`), where text preprocessing, custom model creation, training, and evaluation are carried out. The project implements its own algorithm logic while relying on standard libraries for data handling and vectorization.

### Key Features:
- **Custom Text Preprocessing**: Cleans input data by removing URLs, digits, punctuation, and non-ASCII characters, while normalizing white spaces and text casing.
- **Custom MultinomialNB Classifier**: An object-oriented `MultinomialNB` class created from scratch to calculate prior probabilities, feature likelihoods, and to predict the sentiment of test instances.
- **TF-IDF Vectorization**: Utilizes `TfidfVectorizer` from `scikit-learn` to convert text data into meaningful continuous features.
- **Interactive Review Classifier**: The notebook ends with an interactive cell where users can input their own movie reviews to see how the model categorizes their sentiment in real-time.

### Dataset
The project relies on `moviereviews.csv`, a dataset containing 5,000 movie reviews alongside their corresponding sentiment labels ("positive" or "negative").

## Setup and Requirements
Ensure you have Python 3 installed. You will also need to install the following Python libraries:
```bash
pip install pandas numpy scikit-learn jupyter
```

## Steps to Run
1. **Prepare the Directory**: Ensure that both `CODE_AI_NAIVE_BAYES.ipynb` and `moviereviews.csv` are downloaded and present in the same directory.
2. **Launch Jupyter Notebook**:
   Open a terminal or command prompt, navigate to the directory containing the project files, and run:
   ```bash
   jupyter notebook
   ```
   *(Alternatively, you can open the `.ipynb` file in any compatible IDE like VS Code or JupyterLab.)*
3. **Open the Notebook**: Click on `CODE_AI_NAIVE_BAYES.ipynb` to open it.
4. **Run Cells Sequentially**: Execute the cells from top to bottom.
   - The notebook will automatically read the dataset, clean out empty spaces and null values, and split it into training and testing sets (70% training, 30% testing).
   - The Custom Naive Bayes classifier will be fitted on the training data.
   - The model will be evaluated, displaying a classification report and a confusion matrix visualization representing an accuracy metric around 85%.
5. **Test Your Own Review**: The final execution cell will trigger a prompt: `Enter a movie review to classify:`. Type any custom movie review sequence and hit Enter to observe the model's prediction ("positive" or "negative").
