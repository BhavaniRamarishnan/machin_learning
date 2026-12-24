# from sklearn.linear_model import LinearRegression

# X = [[1],[2],[3],[4],[5]]
# Y = [10,30,50,70,90]

# model = LinearRegression()
# model.fit(X,Y)

# prediction = model.predict([[6]])
# print("Predicted Marks :", prediction)


import pandas as pd
from sklearn.tree import DecisionTreeClassifier

data = pd.DataFrame({
    "study_hours" : [1,2,3,4,5,1,4,5],
    "attendance" : [40,50,65,75,90,45,80,95],
    "result"  : [0,0,1,1,1,0,1,1]
})

x = data[["study_hours","attendance"]]
y = data["result"]

model = DecisionTreeClassifier(
    criterion="gini",
    max_depth= 3,
    random_state= 42
)

model.fit (x,y)   

prediction = model.predict ([[3,70]])

print("Prediction :", "Pass" if prediction[0] == 1 else "Fail")

print("Feature importance : ", model.feature_importances_)
