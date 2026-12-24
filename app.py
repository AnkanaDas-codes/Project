import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

FEATURES = [
    "Avg. Area Income",
    "Avg. Area House Age",
    "Avg. Area Number of Rooms",
    "Avg. Area Number of Bedrooms",
    "Area Population",
]
RANDOM_STATE = 42


@st.cache_resource
def train_model():
    """Train the same Linear Regression model used in Project.ipynb."""
    df = pd.read_csv("housing.csv")
    X, y = df[FEATURES], df["Price"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # IQR limits from the training data only, as in the notebook.
    q1 = X_train.quantile(0.25)
    q3 = X_train.quantile(0.75)
    iqr = q3 - q1
    mask = ((X_train >= q1 - 1.5 * iqr) & (X_train <= q3 + 1.5 * iqr)).all(axis=1)
    X_train, y_train = X_train[mask], y_train[mask]

    model = LinearRegression().fit(X_train, y_train)
    return model, X_train.median()


st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("House Price Predictor")
st.caption(
    "Linear Regression on the synthetic USA Housing dataset. "
    "Prices are in US dollars (USD); the data is synthetic, so estimates are illustrative only."
)

model, medians = train_model()

left, right = st.columns(2)
avg_income = left.number_input(
    "Avg. Area Income (USD)",
    min_value=0.0,
    value=float(round(medians["Avg. Area Income"])),
    step=1000.0,
    format="%.0f",
)
house_age = right.number_input(
    "Avg. Area House Age (years)",
    min_value=0.0,
    value=float(round(medians["Avg. Area House Age"], 1)),
    step=0.1,
    format="%.1f",
)
rooms = left.number_input(
    "Avg. Area Number of Rooms",
    min_value=0.0,
    value=float(round(medians["Avg. Area Number of Rooms"], 1)),
    step=0.1,
    format="%.1f",
)
bedrooms = right.number_input(
    "Avg. Area Number of Bedrooms",
    min_value=0.0,
    value=float(round(medians["Avg. Area Number of Bedrooms"], 1)),
    step=0.1,
    format="%.1f",
)
population = left.number_input(
    "Area Population",
    min_value=0.0,
    value=float(round(medians["Area Population"])),
    step=100.0,
    format="%.0f",
)

row = pd.DataFrame(
    [
        {
            "Avg. Area Income": avg_income,
            "Avg. Area House Age": house_age,
            "Avg. Area Number of Rooms": rooms,
            "Avg. Area Number of Bedrooms": bedrooms,
            "Area Population": population,
        }
    ]
)
estimate = float(model.predict(row[FEATURES])[0])

st.metric("Estimated price", f"${estimate:,.0f}")
st.caption(
    "Held-out test performance: R² 0.918, MAE about $80,800 "
    "(6.5% of the typical $1.25M price)."
)
