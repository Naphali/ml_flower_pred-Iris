# import the necessary libraries
import pickle
import pandas as pd
import streamlit as st
import numpy as np
import seaborn as sns
import matplotlib as plt

# --- Load trained model ---
@st.cache_resource # decorator to cache the loaded model
def load_model(): # creating a function by the name load_midel
    with open("iris_model.pkl", "rib")as file: # opening the pickle file in read binary mode
        model = pickle.load(file) # loading the model from the file
    return model # returning the model

dtree = load_model() # calling the function to load the model

# --- Load dataset for display ---
@st.cache_resource # decorator to cache the loaded model
def load_data(): 
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    column_names = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]
    data = pd.read_csv(url, names=column_names) # reading the dataset from the url
    return data # returning the data

data = load_data() # calling the function to load the data

# --- Streamlit UI ---
st.title("🌸Iris Flower Classifier (Decision Tree Model)")
st.markdown("This app uses a **pre-trained Decision Tree model** to classify Iris flower species")


# --- Dataset Preview ---
st.subheader("📊Dataset Preview")
st.dataframe(data.head())

# --- Prediction Section ---
st.subheader("Make a Prediction")

col1, col2 = st.columns(2)
with col1:
    sepal_length = st.slider("Sepal Length", float(data['sepal']))
