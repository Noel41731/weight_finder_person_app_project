import pandas as pd
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder
mydata = pd.read_csv("big.csv")
le = LabelEncoder()
mydata["Gender_encoded"] = le.fit_transform(mydata[["Gender"]])
mydata["BodyType_encoded"] = le.fit_transform(mydata[["BodyType"]])
x = mydata[["Age","Gender_encoded","BodyType_encoded","Height"]]
y = mydata[["Weight"]]
print(mydata)
model = lm.LinearRegression()
model.fit(x,y)
age = int(input("Enter the age of the person:"))
gender = int(input("Enter the gender of the person:"))
bodytype = int(input("Enter the bodytype of the person:"))
height = int(input("Enter the height of the person:"))
print(model.predict([[age,gender,bodytype,height]]))