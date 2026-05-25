import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# page title
st.title("Car Price prediction App")
st.write("Simple Linear Regression using Engine Size")

# load Data Set
data = pd.read_csv("CarPrice_Assignment.csv")

# Show Dataset
if st.checkbox("Show Dataset"):
    st.write(data.head())

# Features and Target
X = data[['enginesize']].values
y = data['price'].values

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# MSE
mse = mean_squared_error(y_test, y_pred)

st.subheader("Model Performance")
st.write(f"Mean Squared Error: {mse:.2f}")

# User Input
st.subheader("Predict Car Price")

engine_size = st.slider(
    "Select Engine Size",
    min_value=int(data['enginesize'].min()),
    max_value=int(data['enginesize'].max()),
    value=100
)

prediction = model.predict([[engine_size]])

st.success(f"Predicted Car Price: ${prediction[0]:,.2f}")

# Visualization
st.subheader("Engine Size vs Car Price")

fig, ax = plt.subplots()

ax.scatter(X, y)

sorted_X = np.sort(X, axis=0)

ax.plot(
    sorted_X,
    model.predict(sorted_X),
    color='red'
)

ax.set_xlabel("Engine Size")
ax.set_ylabel("Car Price")
ax.set_title("Linear Regression Line")

st.pyplot(fig)