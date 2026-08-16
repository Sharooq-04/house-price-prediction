import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib

# ---------- Page setup ----------
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ---------- Load saved model, scaler, columns ----------
@st.cache_resource
def load_artifacts():
    model = xgb.XGBRegressor()
    model.load_model('house_price_model.json')
    scaler = joblib.load('scaler.pkl')
    model_columns = joblib.load('model_columns.pkl')
    return model, scaler, model_columns

model, scaler, model_columns = load_artifacts()

# ---------- Custom styling ----------
st.markdown("""
    <style>
    .result-box {
        background-color: #1e3d2f;
        border: 1px solid #2e5c46;
        border-radius: 10px;
        padding: 24px;
        text-align: center;
        margin-top: 20px;
    }
    .result-box h2 {
        color: #4ade80;
        font-size: 2.2em;
        margin: 0;
    }
    .result-box p {
        color: #a0a0a0;
        margin-top: 4px;
    }
    </style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.title("🏠 House Price Predictor")
st.caption("Estimate a home's sale price using a tuned XGBoost model trained on the Ames Housing dataset.")
st.divider()

# ---------- Sidebar: inputs ----------
st.sidebar.header("House Details")

st.sidebar.subheader("📐 Size")
gr_liv_area = st.sidebar.number_input("Above Ground Living Area (sq ft)", 300, 6000, 1500, step=50)
total_bsmt_sf = st.sidebar.number_input("Total Basement Area (sq ft)", 0, 3000, 800, step=50)
first_flr_sf = st.sidebar.number_input("1st Floor Area (sq ft)", 300, 3000, 1000, step=50)
second_flr_sf = st.sidebar.number_input("2nd Floor Area (sq ft)", 0, 2000, 0, step=50)

st.sidebar.subheader("🛏️ Rooms & Garage")
overall_qual = st.sidebar.slider("Overall Quality (1=Poor, 10=Excellent)", 1, 10, 5)
garage_cars = st.sidebar.slider("Garage Capacity (cars)", 0, 4, 2)
full_bath = st.sidebar.slider("Full Bathrooms", 0, 4, 2)
half_bath = st.sidebar.slider("Half Bathrooms", 0, 2, 0)
bsmt_full_bath = st.sidebar.slider("Basement Full Bathrooms", 0, 2, 0)
bsmt_half_bath = st.sidebar.slider("Basement Half Bathrooms", 0, 2, 0)

st.sidebar.subheader("📅 Timeline")
year_built = st.sidebar.number_input("Year Built", 1870, 2025, 2000)
year_remod = st.sidebar.number_input("Year Remodeled", 1870, 2025, 2000)
yr_sold = st.sidebar.number_input("Year Sold", 2006, 2025, 2024)

predict_clicked = st.sidebar.button("🔮 Predict Price", use_container_width=True)

# ---------- Main area: summary + result ----------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Living Area", f"{gr_liv_area:,} sq ft")
col2.metric("Total Bathrooms", f"{full_bath + 0.5*half_bath + bsmt_full_bath + 0.5*bsmt_half_bath:.1f}")
col3.metric("Garage Capacity", f"{garage_cars} cars")
col4.metric("House Age", f"{yr_sold - year_built} yrs")

st.write("")

if predict_clicked:
    input_data = pd.DataFrame(np.zeros((1, len(model_columns))), columns=model_columns)

    input_data['OverallQual'] = overall_qual
    input_data['GrLivArea'] = gr_liv_area
    input_data['TotalBsmtSF'] = total_bsmt_sf
    input_data['1stFlrSF'] = first_flr_sf
    input_data['2ndFlrSF'] = second_flr_sf
    input_data['GarageCars'] = garage_cars
    input_data['FullBath'] = full_bath
    input_data['HalfBath'] = half_bath
    input_data['BsmtFullBath'] = bsmt_full_bath
    input_data['BsmtHalfBath'] = bsmt_half_bath
    input_data['YearBuilt'] = year_built
    input_data['YearRemodAdd'] = year_remod
    input_data['YrSold'] = yr_sold

    input_data['TotalSF'] = total_bsmt_sf + first_flr_sf + second_flr_sf
    input_data['HouseAge'] = yr_sold - year_built
    input_data['RemodAge'] = yr_sold - year_remod
    input_data['TotalBath'] = full_bath + 0.5*half_bath + bsmt_full_bath + 0.5*bsmt_half_bath

    input_scaled = scaler.transform(input_data)
    pred_log = model.predict(input_scaled)[0]
    pred_price = np.exp(pred_log)

    st.markdown(f"""
        <div class="result-box">
            <p>Estimated Sale Price</p>
            <h2>${pred_price:,.0f}</h2>
        </div>
    """, unsafe_allow_html=True)
else:
    st.info("👈 Fill in the house details in the sidebar and click **Predict Price** to get an estimate.")

st.divider()
with st.expander("ℹ️ About this model"):
    st.write("""
        This app uses a tuned **XGBoost Regressor** trained on the Ames Housing dataset
        (1,460 homes, 80+ features). The model was cross-validated and achieves an
        RMSE of ~0.12 on log-transformed sale price, explaining roughly 92% of price variation.

        Only the most influential features are collected here for simplicity;
        the underlying model considers many additional factors such as neighborhood,
        exterior material, and lot configuration.
    """)
