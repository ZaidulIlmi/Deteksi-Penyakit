import pandas as pd 
import streamlit as st
from sklearn.tree import DecisionTreeClassifier 
# Import Decision Tree Classifier 
from sklearn.model_selection import train_test_split # Import train_test_split function 
from sklearn import metrics 
#Import scikit-learn metrics module for accuracy calculation 
from sklearn.tree import export_graphviz 
from six import StringIO   
from IPython.display import Image   
import pydotplus
col_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'] 
# load dataset (Pima Indians Diabetes Database) 
# https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database 
pima = pd.read_csv("diabetes.csv", header=0, names=col_names)
st.title("Pima Indians Diabetes Database")
st.table(pima.head())

#Split dataset in features and target variable 
feature_cols = ['Pregnancies', 'Insulin', 'BMI', 
'Age','Glucose','BloodPressure','DiabetesPedigreeFunction'] 
X = pima[feature_cols] # Features 
y = pima.Outcome # Target variable 

# Split dataset menjadi training set dan test set 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
random_state=1) # 70% training dan 30% test 
# Membuat objek decision tree 
clf = DecisionTreeClassifier() 
# Train Decision Tree 
clf = clf.fit(X_train,y_train) 
# Hasil prediksi pada test set 
y_pred = clf.predict(X_test)
st.subheader("Hasil Prediksi")
st.write("Accuracy:", metrics.accuracy_score(y_test, y_pred))

dot_data = StringIO() 
export_graphviz(clf, out_file=dot_data, filled=True, rounded=True, special_characters=True,feature_names = feature_cols,class_names=['0','1']) 
graph = pydotplus.graph_from_dot_data(dot_data.getvalue())   
graph.write_png('diabetes.png')
 
Image(graph.create_png())  

# Create Decision Tree classifer object 
clf = DecisionTreeClassifier(criterion="entropy", max_depth=3) 
 
# Train Decision Tree Classifer 
clf = clf.fit(X_train,y_train) 
 
#Predict the response for test dataset 
y_pred = clf.predict(X_test) 
 
# Model Accuracy, how often is the classifier correct? 
print("Accuracy:",metrics.accuracy_score(y_test, y_pred)) 

dot_data = StringIO() 
export_graphviz(clf, out_file=dot_data, 
                           filled=True, rounded=True, 
                special_characters=True,feature_names = 
feature_cols,class_names=['0','1']) 
graph = pydotplus.graph_from_dot_data(dot_data.getvalue())   
graph.write_png('diabetes.png') 
 
Image(graph.create_png())   
