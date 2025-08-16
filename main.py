# Random Forest

import seaborn as sans
import numpy as np
import matplotlib.pyplot as matpat
import pandas as pd

data = pd.read_csv("C:/Users/diego/JetLearn/ML & AI/Lesson 6/student-mat.csv")

print(data.head(20))
print(data.info())

from sklearn.preprocessing import LabelEncoder

labelencoder = LabelEncoder()

data["school"] = labelencoder.fit_transform(data["school"])
data["sex"] = labelencoder.fit_transform(data["sex"])
data["famsize"] = labelencoder.fit_transform(data["famsize"])
data["Pstatus"] = labelencoder.fit_transform(data["Pstatus"])
data["Mjob"] = labelencoder.fit_transform(data["Mjob"])
data["Fjob"] = labelencoder.fit_transform(data["Fjob"])
data["reason"] = labelencoder.fit_transform(data["reason"])
data["guardian"] = labelencoder.fit_transform(data["guardian"])
data["schoolsup"] = labelencoder.fit_transform(data["schoolsup"])
data["famsup"] = labelencoder.fit_transform(data["famsup"])
data["paid"] = labelencoder.fit_transform(data["paid"])
data["activities"] = labelencoder.fit_transform(data["activities"])
data["nursery"] = labelencoder.fit_transform(data["nursery"])
data["higher"] = labelencoder.fit_transform(data["higher"])
data["internet"] = labelencoder.fit_transform(data["internet"])
data["romantic"] = labelencoder.fit_transform(data["romantic"])

data.drop('G1', axis = 1, inplace = True)
data.drop('G2', axis = 1, inplace = True)

X = data[["school", "sex", "age", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "reason", "guardian", "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]]

Y = data["G3"]

from sklearn.model_selection import train_test_split

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size = 0.2, random_state = 2)

from sklearn.ensemble import RandomForestClassifier

#n_estimators = 100 - num of trees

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