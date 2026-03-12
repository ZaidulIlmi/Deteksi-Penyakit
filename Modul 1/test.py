import pandas as pd 
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.tree import DecisionTreeClassifier # Import Decision Tree Classifier 
from sklearn.model_selection import train_test_split # Import train_test_split function 
from sklearn import metrics #Import scikit-learn metrics module for accuracy calculation
from sklearn.tree import export_graphviz 
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from six import StringIO
from IPython.display import Image   
import pydotplus 

col_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']

pima = pd.read_csv("diabetes.csv", header=0, names=col_names)

feature_cols = ['Pregnancies', 'Insulin', 'BMI', 'Age','Glucose','BloodPressure','DiabetesPedigreeFunction'] 
X = pima[feature_cols] # Features 
y = pima.Outcome # Target variable

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1) # 70% training dan 30% test
# Membuat objek decision tree
clf = DecisionTreeClassifier()
# Train Decision Tree
clf = clf.fit(X_train,y_train)
dot_data = StringIO()
export_graphviz(clf, out_file=dot_data, filled=True, rounded=True, special_characters=True, feature_names = feature_cols,class_names=['0','1'])
graph = pydotplus.graph_from_dot_data(dot_data.getvalue())
graph.write_png('diabetes-model-dt_lama.png')
Image(graph.create_png())
st.image('diabetes-model-dt_lama.png', caption='Model Decision Tree Sebelum Hyperparameter Tuning')

# Create Decision Tree classifer object
clf = DecisionTreeClassifier(criterion="entropy", max_depth=3)
# Train Decision Tree Classifer
clf = clf.fit(X_train,y_train)
#Predict the response for test dataset
y_pred = clf.predict(X_test)
dot_data = StringIO()
export_graphviz(clf, out_file=dot_data, filled=True, rounded=True, special_characters=True, feature_names = feature_cols,class_names=['0','1'])
graph = pydotplus.graph_from_dot_data(dot_data.getvalue())
graph.write_png('diabetes-model-dt_baru.png')
st.image('diabetes-model-dt_baru.png', caption='Model Decision Tree Setelah Hyperparameter Tuning')
Image(graph.create_png())

# Penyakit Jantung Random Forest
df = pd.read_csv('heart_v2.csv') 
st.dataframe(df.head())
# Putting feature variable to X 
X = df.drop('heart disease',axis=1) 
# Putting response variable to y 
y = df['heart disease']
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42) 
X_train.shape, X_test.shape 
# Create Decision Tree classifer object 
clf = DecisionTreeClassifier(criterion="entropy", max_depth=3)
 
# Train Random Forest Classifer
clf = clf.fit(X_train,y_train)
rf = RandomForestClassifier(random_state=42, n_jobs=-1)
classifier_rf = RandomForestClassifier(random_state=42, n_jobs=-1, max_depth=5, n_estimators=100, oob_score=True)
classifier_rf.fit(X_train, y_train)
params = { 
    'max_depth': [2,3,5,10,20],
    'min_samples_leaf': [5,10,20,50,100,200],
    'n_estimators': [10,25,30,50,100,200]
}
# Instantiate the grid search model
grid_search = GridSearchCV(estimator=rf, param_grid=params, cv = 4, n_jobs=-1, verbose=1, scoring="accuracy")
grid_search.fit(X_train, y_train)
print(grid_search.best_score_)
rf_best = grid_search.best_estimator_
print(rf_best)
from sklearn.tree import plot_tree
plt.figure(figsize=(80,40))
plot_tree(rf_best.estimators_[5], feature_names = X.columns,class_names=['Disease', "No Disease"],filled=True)
st.header("Visualisasi Random Forest")
st.pyplot(plt)