import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

st.title("🚗 Gari ki detail likho, price khud aa jayegi!")

# Data load karo
url = "https://raw.githubusercontent.com/krishnaik06/Car-Price-Prediction/master/car%20data.csv"
df = pd.read_csv(url)

# Sahi column ke naam
df_model = df[['Year', 'Present_Price', 'Kms_Driven', 'Fuel_Type', 'Seller_Type', 'Transmission', 'Owner', 'Selling_Price']]
df_model = pd.get_dummies(df_model, columns=['Fuel_Type', 'Seller_Type', 'Transmission'], drop_first=True)

X = df_model.drop('Selling_Price', axis=1)
y = df_model['Selling_Price']

model = LinearRegression()
model.fit(X, y)

# User se input
year = st.number_input("Year (kis saal ki gari hai?)", 2000, 2026, 2018)
present_price = st.number_input("Present Price (Lakh me, nayi ki price)", 1.0, 100.0, 5.0)
kms = st.number_input("Kitni chali hui hai? (Kms)", 0, 500000, 30000)
owner = st.selectbox("Kitne Owner pehle the?", [0, 1, 2, 3])
fuel = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'CNG'])
seller = st.selectbox("Seller Type", ['Dealer', 'Individual'])
trans = st.selectbox("Transmission", ['Manual', 'Automatic'])

if st.button("Price Batao"):
    # Input ko same format me badlo jaisa training me tha
    input_data = {'Year': year, 'Present_Price': present_price, 'Kms_Driven': kms, 'Owner': owner}
    for col in X.columns:
        if col not in input_data:
            input_data[col] = 0
    
    if fuel == 'Petrol':
        if 'Fuel_Type_Petrol' in input_data: input_data['Fuel_Type_Petrol'] = 1
    if seller == 'Individual':
        if 'Seller_Type_Individual' in input_data: input_data['Seller_Type_Individual'] = 1
    if trans == 'Manual':
        if 'Transmission_Manual' in input_data: input_data['Transmission_Manual'] = 1

    # Order sahi karo
    final_input = pd.DataFrame([input_data])[X.columns]
    price = model.predict(final_input)[0]
    st.success(f"💰 Andaza Price: {price:.2f} Lakh Rupay")
    st.balloons()

