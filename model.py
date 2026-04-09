import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pickle

data = pd.read_csv("dataset.csv")

X = data[['Hours']]
y = data['Marks']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

pickle.dump((model, accuracy), open("model.pkl", "wb"))

print("Model trained successfully!")
print("Accuracy:", accuracy)