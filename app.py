import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

st.title("Car Price Predictor - Showroom App 🚗")
st.write("Gari ki detail likho, price khud aa jayegi!")

# Data Load
url = "https://raw.githubusercontent.com/krishnaik06/Car-Price-Prediction/master/car%20data.csv"
df = pd.read_csv(url)
df['Car_Age'] = 2020 - df['Year']
df_model = df.drop(['Car_Name', 'Year'], axis=1)
df_model = pd.get_dummies(df_model, columns=['Fuel_Type','Selling_type','Transmission'], drop_first=True)
X = df_model.drop('Selling_Price', axis=1)
y = df_model['Selling_Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Inputs
Present_Price = st.number_input("Nayi Gari ki Price (Lakh me)", value=10.5)
Driven_kms = st.number_input("Kitni Chali hui hai? (KM)", value=30000)
Owner = st.number_input("Kitne Owner badle? (0,1,2)", value=0)
Car_Age = st.number_input("Gari Kitni Purani hai? (Age)", value=5)
Fuel_Type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
Selling_type = st.selectbox("Kon Bech Raha hai?", ["Dealer", "Individual"])
Transmission = st.selectbox("Transmission", ["Manual", "Automatic"])

if st.button("Price Maloom Karo"):
    new_car = pd.DataFrame({
        'Present_Price': [Present_Price],
        'Driven_kms': [Driven_kms],
        'Owner': [Owner],
        'Car_Age': [Car_Age],
        'Fuel_Type': [Fuel_Type],
        'Selling_type': [Selling_type],
        'Transmission': [Transmission]
    })
    new_car_encoded = pd.get_dummies(new_car, columns=['Fuel_Type','Selling_type','Transmission'], drop_first=True)
    new_car_encoded = new_car_encoded.reindex(columns=X.columns, fill_value=0)
    price = model.predict(new_car_encoded)[0]
    st.success(f"Is Gari ki Price: {price:.2f} Lakh Rs")
