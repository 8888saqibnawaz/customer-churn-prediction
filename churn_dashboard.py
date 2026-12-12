import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Dashboard", layout="wide")
st.title("Customer Churn Dashboard")

FEATURES = ["gender", "age", "city", "tenure_months", "contract", "internet_service",
            "payment_method", "support_tickets", "late_payments",
            "monthly_charges", "total_charges"]


@st.cache_resource
def load_model():
    return joblib.load("churn_model.joblib")


try:
    model = load_model()
except FileNotFoundError:
    st.error("churn_model.joblib not found. Run the notebook first.")
    st.stop()


def add_risk(df):
    out = df.copy()
    out["churn_probability"] = model.predict_proba(df[FEATURES])[:, 1].round(3)
    out["risk"] = pd.cut(out["churn_probability"], [0, 0.35, 0.65, 1],
                         labels=["Low", "Medium", "High"], include_lowest=True)
    return out


tab1, tab2 = st.tabs(["One customer", "Many customers (CSV)"])

# ---------- TAB 1: one customer ----------
with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        age = st.slider("Age", 18, 75, 35)
        city = st.selectbox("City", ["Peshawar", "Lahore", "Karachi", "Islamabad", "Quetta", "Multan"])
        tenure = st.slider("Tenure (months)", 1, 72, 12)
    with c2:
        contract = st.selectbox("Contract", ["Monthly", "1-Year", "2-Year"])
        internet = st.selectbox("Internet service", ["Fiber", "DSL", "None"])
        payment = st.selectbox("Payment method", ["Card", "Cash", "Online"])
    with c3:
        tickets = st.slider("Support tickets", 0, 10, 1)
        late = st.slider("Late payments", 0, 10, 0)
        charges = st.slider("Monthly charges", 15.0, 130.0, 65.0)

    if st.button("Predict"):
        row = pd.DataFrame([{
            "gender": gender, "age": age, "city": city, "tenure_months": tenure,
            "contract": contract, "internet_service": internet, "payment_method": payment,
            "support_tickets": tickets, "late_payments": late,
            "monthly_charges": charges, "total_charges": round(charges * tenure, 2),
        }])
        res = add_risk(row).iloc[0]
        st.metric("Churn probability", f"{res['churn_probability']:.0%}")
        if res["risk"] == "High":
            st.error("High risk: call the customer or give an offer.")
        elif res["risk"] == "Medium":
            st.warning("Medium risk: keep an eye on this customer.")
        else:
            st.success("Low risk.")

# ---------- TAB 2: CSV upload ----------
with tab2:
    st.write("CSV needs these columns: " + ", ".join(FEATURES))
    file = st.file_uploader("Upload CSV", type="csv")
    if file:
        data = pd.read_csv(file, keep_default_na=False, na_values=[""])
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
            st.stop()
        result = add_risk(data)

        a, b, c = st.columns(3)
        a.metric("Total customers", len(result))
        b.metric("High risk", int((result["risk"] == "High").sum()))
        c.metric("Average churn probability", f"{result['churn_probability'].mean():.0%}")

        st.subheader("Customers by risk")
        st.bar_chart(result["risk"].value_counts())

        st.subheader("High-risk list")
        high = result[result["risk"] == "High"].sort_values("churn_probability", ascending=False)
        st.dataframe(high, use_container_width=True)

        st.download_button("Download full result", result.to_csv(index=False),
                           "churn_results.csv", "text/csv")
