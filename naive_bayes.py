import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

tfidf = TfidfVectorizer(stop_words = "english" )

#data cleaning and removing null, white space
df = pd.read_csv("moviereviews.csv")
df = df[~df['review'].str.isspace()]
df.dropna(inplace = True)

def train_test_split(df, test_size = 0.15, r_state = 1 ):
    #separate into training and testing data
    testing_data = df.sample(frac = test_size, random_state = r_state)
    training = df.drop(testing_data.index)
    training.reset_index(inplace=True)

    #separate into X(Features) and Y(Target) for training and testing
    return training["review"], training["label"], testing_data["review"], testing_data["label"]


def transform_tfidf(Input_Data_Values):
    #convert Reviews into TF-IDF value matrix
    Input_Data_Values_tfidf= tfidf.fit_transform(Input_Data_Values)

    # Create a DataFrame for easy viewing
    Input_Data_Values_tfidf = pd.DataFrame(
        Input_Data_Values_tfidf.toarray(),
        columns=tfidf.get_feature_names_out()
    )  # if sparse
    return Input_Data_Values_tfidf


def transform_test_tfidf(Input_Data_Values):
    rows = []
    for index, values in Input_Data_Values.items():
        # Transform one review at a time using the vocabulary learned on train data.
        row_tfidf = tfidf.transform([values]).toarray()[0]
        rows.append(row_tfidf)

    Input_Data_Values_tfidf = pd.DataFrame(
        rows,
        columns=tfidf.get_feature_names_out(),
        index=Input_Data_Values.index
    )
    return Input_Data_Values_tfidf


#____________________________________________________________

class MultinomialNB:
    # Constructor (initializes instance attributes)
    def __init__(self, alpha = 1.0):
        self.alpha = alpha  # Instance attribute
        self.Pc1 = 0
        self.Pc2 = 1
        self.vocab_size = 0
        self.input_sum_value = 0.0
        self.c1_counts_dict = {}
        self.c2_counts_dict = {}
        self.word = ""
        self.classes = []


    def fit(self, X, Y):
        self.classes = Y.unique().tolist()
        c1_feature_mat = X[Y == self.classes[0]]
        c2_feature_mat = X[Y == self.classes[1]]
        Nc1 = len(c1_feature_mat)
        Nc2 = len(c2_feature_mat) 
        self.Pc1 = Nc1 / (Nc1+Nc2)
        self.Pc2 = Nc2 / (Nc1+Nc2)

        self.vocab_size = len(X.columns)

        c1_count_series = c1_feature_mat.sum()
        c1_total = c1_count_series.sum()
        self.c1_counts_dict = c1_count_series.to_dict()
        self.c1_counts_dict['total'] = c1_total

        c2_count_series = c2_feature_mat.sum()
        c2_total = c2_count_series.sum()
        self.c2_counts_dict = c2_count_series.to_dict()
        self.c2_counts_dict['total'] = c2_total

    def _class1(self, c1_sum_dict, Pc1):
        if self.word in c1_sum_dict:
            word_count = c1_sum_dict[self.word]
            total_word = c1_sum_dict['total']
            word_prob = (word_count + self.alpha) / (total_word + self.vocab_size)
            return self.input_sum_value * np.log(word_prob)  # Dictionary lookup - O(1)
        else:
            return 0

    def _class2(self, c2_sum_dict, Pc1):
        if self.word in c2_sum_dict:
            word_count = c2_sum_dict[self.word]
            total_word = c2_sum_dict['total']
            word_prob = (word_count + self.alpha) / (total_word + self.vocab_size)
            return self.input_sum_value * np.log(word_prob)  # Dictionary lookup - O(1)
        else:
            return 0
        
    def predict(self, input_x):
        y_pred = []
        for _, row in input_x.iterrows():
            P_c1_x = np.log(self.Pc1)
            P_c2_x = np.log(self.Pc2)

            for word, input_sum_value in row.items():
                if input_sum_value == 0:
                    continue
                self.word = word
                self.input_sum_value = input_sum_value
                P_c1_x += self._class1(self.c1_counts_dict, self.Pc1)
                P_c2_x += self._class2(self.c2_counts_dict, self.Pc2)

            if P_c1_x > P_c2_x:
                y_pred.append(self.classes[0])
            else:
                y_pred.append(self.classes[1])

        return y_pred

#___________________________________________________



x_train, y_train , x_test, y_test = train_test_split(df, 0.3, 50)
x_train = transform_tfidf(x_train)

x_test_one_by_one = transform_test_tfidf(x_test)

multinb = MultinomialNB()
multinb.fit(x_train,y_train)
y_predict = multinb.predict(x_test_one_by_one)

print(classification_report(y_test, y_predict))

ConfusionMatrixDisplay.from_predictions(y_test, y_predict)

