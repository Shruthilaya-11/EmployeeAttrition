import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
#Load Dataset
st.title("Employee Attrition Dashboard")
st.markdown("Interactive dashboard for HR teams to analyze attrition trends and predict at-risk employees.")

@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\Shruthilaya\GUVI\Employee-Attrition - Employee-Attrition.csv")
    return df

df = load_data()

#Filters
st.sidebar.header("Filter Data")

department = st.sidebar.multiselect("Select Department", options=df["Department"].unique(), default=df["Department"].unique())
job_role = st.sidebar.multiselect("Select Job Role", options=df["JobRole"].unique(), default=df["JobRole"].unique())
overtime = st.sidebar.multiselect("Select Overtime", options=df["OverTime"].unique(), default=df["OverTime"].unique())

filtered_df = df[(df["Department"].isin(department)) & 
                 (df["JobRole"].isin(job_role)) & 
                 (df["OverTime"].isin(overtime))]

st.write(f"### Filtered Dataset ({filtered_df.shape[0]} Employees)")
st.dataframe(filtered_df.head())

#Overview
st.subheader("Attrition Overview")

fig, ax = plt.subplots()
sns.countplot(data=filtered_df, x="Attrition", palette="Set2", ax=ax)
st.pyplot(fig)
st.subheader("🔍 Attrition by Key Factors")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    sns.countplot(data=filtered_df, x="Department", hue="Attrition", palette="Set1", ax=ax)
    plt.xticks(rotation=30)
    st.pyplot(fig)

with col2:
    fig, ax = plt.subplots()
    sns.countplot(data=filtered_df, x="JobRole", hue="Attrition", palette="Set3", ax=ax)
    plt.xticks(rotation=45, ha="right")
    st.pyplot(fig)


st.subheader("Predict At-Risk Employees")

# Encode target
df_model = df.copy()
df_model["Attrition"] = df_model["Attrition"].map({"Yes": 1, "No": 0})

# One-hot encode categorical features
df_model = pd.get_dummies(df_model, drop_first=True)

X = df_model.drop("Attrition", axis=1)
y = df_model["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Predictions
pred_proba = rf.predict_proba(X_test)[:,1]

# Show top at-risk employees
at_risk = pd.DataFrame({"EmployeeIndex": y_test.index, "AttritionRisk": pred_proba})
at_risk = at_risk.sort_values(by="AttritionRisk", ascending=False).head(10)

st.write("### 🔥 Top 10 At-Risk Employees")
st.dataframe(at_risk)

st.subheader("Key Drivers of Attrition (Feature Importance)")

importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)[:10]

fig, ax = plt.subplots()
sns.barplot(x=importances.values, y=importances.index, palette="coolwarm", ax=ax)
plt.title("Top 10 Features Driving Attrition")
st.pyplot(fig)
