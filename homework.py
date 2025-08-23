# Random Forest

import seaborn as sans
import numpy as np
import matplotlib.pyplot as matpat
import pandas as pd

data = pd.read_csv("C:/Users/diego/JetLearn/ML & AI/Lesson 6/car.csv")

print(data.head(20))
print(data.info())

data.columns = ("sales", "maintainence", "doors", "persons", "boot_space", "safety", "class")

from sklearn.preprocessing import LabelEncoder

label_encoder = LabelEncoder()

data["sales"] = label_encoder.fit_transform(data["sales"])
data["maintainence"] = label_encoder.fit_transform(data["maintainence"])
data["doors"] = label_encoder.fit_transform(data["doors"])
data["persons"] = label_encoder.fit_transform(data["persons"])
data["boot_space"] = label_encoder.fit_transform(data["boot_space"])
data["safety"] = label_encoder.fit_transform(data["safety"])
data["class"] = label_encoder.fit_transform(data["class"])

print(data.head(20))
print(data.info())
X = data[["sales", "maintainence", "doors", "persons", "boot_space", "safety"]]
Y = data["class"]

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 2)

from sklearn.ensemble import RandomForestClassifier

classifier = RandomForestClassifier(n_estimators = 100)

classifier.fit(X_train, Y_train)

Y_pred = classifier.predict(X_test)

from sklearn.metrics import confusion_matrix

matrix_neo = confusion_matrix(Y_test, Y_pred)

sans.heatmap(matrix_neo, annot = True, fmt = "d")

matpat.title("Confusion Matrix")
matpat.xlabel("Prediction")
matpat.ylabel("Actuality")
matpat.show()