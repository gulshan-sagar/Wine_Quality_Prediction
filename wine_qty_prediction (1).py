# Importing the dependencies

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Data Collection

#loading the data set to a Pandas Dataframes
wine_dataset=pd.read_csv('/content/winequality-red.csv')

#loading the data set no of rows and columns using the shape function
wine_dataset.shape

#first 5 row of the dataset
wine_dataset.head()

#checking for the missing values
# this will tell about each row and column but when we use sum() it will tell total  null values present in this given dataset
wine_dataset.isnull().sum()

#we can also add the missing values or drop that row ....we can replace the missing place with the avg value of that colum or otherwise we can drop that row

# Data Analysis and Visualization

#visualizng the statistical measures of the dataset...
wine_dataset.describe()

#now we will be calculating the no. of values for each quality (konsi quality value zyda hai we will be calculating it...)
sns.catplot(x='quality',data=wine_dataset,kind='count')

#now we will be taking the random column and checking the correlation btw quality value and any other random column so we will correlate it
#taking the graph plotted between the volatile acidity vs quality
#using matplotlib for the bar graph

plot=plt.figure(figsize=(5,5))
sns.barplot(x='quality',y='volatile acidity',data=wine_dataset)

#till now we can conclude that if the wine's volatile acidity is high then wine quality is low :- means wine quality inversely prop to volatile acidity
# now checking for other columns

# now checking for the citric acid vs quality
plot=plt.figure(figsize=(5,5))
sns.barplot(x='quality',y='citric acid',data=wine_dataset)

#now we can conclude that citric acid value is low when the quality is low so it is directly proportional to quality and inversely to the volatile acidity

#by this we can check for the each column present in this dataset and find correlation with the quality column...

# Correlation

# 1.Positive Correlation :- it refers to directly proportionality

# 2.Negative Correlation :- it refers to indirect proportionality

# first we have to find the correlation between all of these column
correlation=wine_dataset.corr()

# now we re going to plot the heatmap to understand the relation between the columns
plt.figure(figsize=(10,10))
# now this time we need a bigger plot map
sns.heatmap(correlation, cbar=True , square=True , fmt='.1f', annot=True , annot_kws={'size':8}, cmap='Blues')

# cbar is used:- color kya value btarha hai,  square :- ye btaega jo ye heatmap k data nikla hai kis shape ke box me hoga
# fmt :- it will tell the annot kitne decimal point tk hoga , annot :- it will tell the column head which indicate correlation between the two column which is indicated by the square box
# annot_kws:- it will tell the size of the annot value in the square box , cmap :- it will tell the colour of the heatmap boxes

#this colour bar value states that if the colour is more darker than it is directly proportional && if it is lighter than it means it is inversely proportional

#quality ke column me jo jo dark ho it is directly proportional and if it lighter in the quality column then that row wise factor is inversely proportional..

#let us separate the data and label(quality wala column hi alg krdenge baaki column ke data se and store it somewhere)

X=wine_dataset.drop('quality',axis=1)

print(X)

#ab hum quality wale column ko alg variable me store krana chahenge as we know the X variable stores the 11 columns quality wale col k alawa

# Label Binarization

# acc to label binarization hum log 7,8 value wale quality ko good wine me consider krlenge and less than 7 ko not good aur us quality col ko alg jagaha store kradenge

Y=wine_dataset['quality'].apply(lambda y_value:1 if y_value>=7 else 0)

print(Y)

# Splitting of the Train & Test Data

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=3)
# test_size=0.2 means that the 20% of the original data is stored as the test data
#random state means

# lets check how much rows are used as training and the test data..
print(Y.shape,Y_test.shape,Y_train.shape)

# Training of Model:

# Random Forest Model

model=RandomForestClassifier()

#random forest model comes in ensemble methods and it combines of many simple single decision tree and took the major result of all of the decision tree so that it is more accurate

#training the model using train data
model.fit(X_train,Y_train)

# Model Evaluation

# Accuracy Score

X_test_prediction=model.predict(X_test)
test_data_accuracy=accuracy_score(X_test_prediction,Y_test)

print(test_data_accuracy)

#our accuracy score is 0.9375 which means it is predicting the correct values for the 93.75% test data which is much better than the single decision tree

# Building a predictive system (without giving y_train data so it has to predict on the basis of x_train data)

input_data=(7.3,0.65,0.0,1.2,0.065,15.0,21.0,0.9946,3.39,0.47,10.0)
# it is in the form of the tuple but i have to convert it to the numpy array

input_data_as_numpy_array=np.asarray(input_data)

#now we'll be reshaping the data as we know our model is made for thousands of input data to predict so will reshape the data for only one instance
input_data_reshaped=input_data_as_numpy_array.reshape(1,-1)

prediction=model.predict(input_data_reshaped)

print(prediction)

if(prediction[0]==1):
  print('The Wine is Good Quality Wine')
else:
  print('The Wine is Not Good Quality Wine')

