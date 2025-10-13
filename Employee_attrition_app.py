import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, RocCurveDisplay)
import numpy as np


# Load Dataset

st.title("Employee Attrition Dashboard")


@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\Shruthilaya\GUVI\Employee-Attrition - Employee-Attrition.csv")
    return df

df = load_data()

# Data Cleaning & Feature Creation

df = df.drop_duplicates()
df = df.fillna(df.median(numeric_only=True))
df["ExternalExperience"] = df["TotalWorkingYears"] - df["YearsAtCompany"]
df["ExternalExperience"] = df["ExternalExperience"].apply(lambda x: x if x > 0 else 0)
df["OverTimeFlag"] = df["OverTime"].map({"Yes": 1, "No": 0})
df["IncomePerYearAtCompany"] = df["MonthlyIncome"] / (df["YearsAtCompany"] + 1)

# Sidebar Filters
st.sidebar.header("Filter Data")
department = st.sidebar.multiselect("Select Department", options=df["Department"].unique(), default=df["Department"].unique())
job_role = st.sidebar.multiselect("Select Job Role", options=df["JobRole"].unique(), default=df["JobRole"].unique())
overtime = st.sidebar.multiselect("Select Overtime", options=df["OverTime"].unique(), default=df["OverTime"].unique())

filtered_df = df[(df["Department"].isin(department)) & 
                 (df["JobRole"].isin(job_role)) & 
                 (df["OverTime"].isin(overtime))]

st.write(f"### Filtered Dataset ({filtered_df.shape[0]} Employees)")
st.dataframe(filtered_df.head())

# Overview Visualizations

st.subheader("Attrition Overview")
fig, ax = plt.subplots()
sns.countplot(data=filtered_df, x="Attrition", palette="Set2", ax=ax)
st.pyplot(fig)

st.subheader(" Attrition by Key Factors")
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


# Attrition Model
df_attr = df.copy()
df_attr["Attrition"] = df_attr["Attrition"].map({"Yes":1, "No":0})
df_attr = pd.get_dummies(df_attr, drop_first=True)
X_attr = df_attr.drop("Attrition", axis=1)
y_attr = df_attr["Attrition"]

X_train_attr, X_test_attr, y_train_attr, y_test_attr = train_test_split(
    X_attr, y_attr, test_size=0.2, random_state=42, stratify=y_attr
)

scaler_attr = StandardScaler()
X_train_attr_scaled = scaler_attr.fit_transform(X_train_attr)
X_test_attr_scaled = scaler_attr.transform(X_test_attr)

# Random Forest with hyperparameter tuning
param_dist = {
    'n_estimators': [100, 200, 300, 400],
    'max_depth': [None, 5, 10, 20],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'bootstrap': [True, False]
}
rf_base = RandomForestClassifier(random_state=42)
rf_search = RandomizedSearchCV(rf_base, param_distributions=param_dist,
                               n_iter=20, scoring='f1', cv=3, random_state=42, n_jobs=-1)
rf_search.fit(X_train_attr_scaled, y_train_attr)
best_rf_attr = rf_search.best_estimator_


#  Performance Model
features_perf = ["Education", "JobInvolvement", "JobLevel", "MonthlyIncome",
                 "YearsAtCompany", "YearsInCurrentRole", "TotalWorkingYears",
                 "ExternalExperience", "OverTimeFlag", "IncomePerYearAtCompany"]

df_perf = df[features_perf + ["PerformanceRating"]].dropna()
X_perf = df_perf.drop("PerformanceRating", axis=1)
y_perf = df_perf["PerformanceRating"]

X_train_perf, X_test_perf, y_train_perf, y_test_perf = train_test_split(X_perf, y_perf, test_size=0.2, random_state=42)
scaler_perf = StandardScaler()
X_train_perf_scaled = scaler_perf.fit_transform(X_train_perf)
X_test_perf_scaled = scaler_perf.transform(X_test_perf)

rf_perf = RandomForestClassifier(random_state=42)
rf_perf.fit(X_train_perf_scaled, y_train_perf)

# 3Promotion Model (promoted within 3 years = Yes)
features_promo = ["JobLevel", "TotalWorkingYears", "YearsInCurrentRole",
                  "PerformanceRating", "Education", "ExternalExperience",
                  "OverTimeFlag", "IncomePerYearAtCompany"]

df["Promoted"] = df["YearsSinceLastPromotion"].apply(lambda x: 1 if x <= 3 else 0)
df_promo = df[features_promo + ["Promoted"]].dropna()
X_promo = df_promo.drop("Promoted", axis=1)
y_promo = df_promo["Promoted"]

X_train_promo, X_test_promo, y_train_promo, y_test_promo = train_test_split(X_promo, y_promo, test_size=0.2, random_state=42)
scaler_promo = StandardScaler()
X_train_promo_scaled = scaler_promo.fit_transform(X_train_promo)
X_test_promo_scaled = scaler_promo.transform(X_test_promo)

rf_promo = RandomForestClassifier(random_state=42)
rf_promo.fit(X_train_promo_scaled, y_train_promo)

tab1, tab2, tab3 = st.tabs(["Attrition Prediction", "Performance Rating Prediction", "Promotion Likelihood Prediction"])

# ATTRITION PREDICTION

with tab1:
    st.subheader("Predict At-Risk Employees (Attrition)")
    st.markdown("### Input Employee Data")

    Age = st.number_input("Age", min_value=18, max_value=65, value=30, key="attrition_age")
    TotalWorkingYears = st.number_input("Total Working Years", min_value=0, max_value=40, value=5, key="attrition_totalworking")
    YearsAtCompany = st.number_input("Years at Company", min_value=0, max_value=40, value=3, key="attrition_yearsatcompany")
    OverTimeFlag = st.selectbox("Overtime", options=[0,1], key="attrition_overtime")
    MonthlyIncome = st.number_input("Monthly Income", min_value=0, value=50000, key="attrition_monthlyincome")

    ExternalExperience = max(0, TotalWorkingYears - YearsAtCompany)
    IncomePerYearAtCompany = MonthlyIncome / (YearsAtCompany + 1)

    input_df = pd.DataFrame({
        "Age":[Age],
        "TotalWorkingYears":[TotalWorkingYears],
        "YearsAtCompany":[YearsAtCompany],
        "OverTimeFlag":[OverTimeFlag],
        "ExternalExperience":[ExternalExperience],
        "IncomePerYearAtCompany":[IncomePerYearAtCompany]
    })
    input_df = input_df.reindex(columns=X_attr.columns, fill_value=0)
    input_scaled = scaler_attr.transform(input_df)

    if st.button("Predict Attrition Risk", key="attrition_predict"):
        risk = best_rf_attr.predict_proba(input_scaled)[:,1][0]
        st.write(f"Predicted Attrition Risk: **{risk:.2f}**")


# PERFORMANCE PREDICTION

with tab2:
    st.subheader("Predict Employee Performance Rating")
    st.markdown("### Input Employee Data")

    Education = st.selectbox("Education Level", options=[1,2,3,4,5], key="perf_education")
    JobInvolvement = st.slider("Job Involvement", 1,4,3, key="perf_jobinvolvement")
    JobLevel = st.number_input("Job Level", min_value=1, max_value=5, value=2, key="perf_joblevel")
    MonthlyIncome = st.number_input("Monthly Income", min_value=0, value=50000, key="perf_monthlyincome")
    YearsAtCompany = st.number_input("Years at Company", value=3, key="perf_yearsatcompany")
    YearsInCurrentRole = st.number_input("Years in Current Role", value=2, key="perf_yearsincurrentrole")
    TotalWorkingYears = st.number_input("Total Working Years", value=5, key="perf_totalworking")
    OverTimeFlag = st.selectbox("Overtime", options=[0,1], key="perf_overtime")

    ExternalExperience = max(0, TotalWorkingYears - YearsAtCompany)
    IncomePerYearAtCompany = MonthlyIncome / (YearsAtCompany + 1)

    input_df = pd.DataFrame({
        "Education":[Education],
        "JobInvolvement":[JobInvolvement],
        "JobLevel":[JobLevel],
        "MonthlyIncome":[MonthlyIncome],
        "YearsAtCompany":[YearsAtCompany],
        "YearsInCurrentRole":[YearsInCurrentRole],
        "TotalWorkingYears":[TotalWorkingYears],
        "ExternalExperience":[ExternalExperience],
        "OverTimeFlag":[OverTimeFlag],
        "IncomePerYearAtCompany":[IncomePerYearAtCompany]
    })
    input_df = input_df.reindex(columns=X_perf.columns, fill_value=0)
    input_scaled = scaler_perf.transform(input_df)

    if st.button("Predict Performance Rating", key="perf_predict"):
        prediction = rf_perf.predict(input_scaled)[0]
        st.write(f"Predicted Performance Rating: **{prediction}**")


# PROMOTION PREDICTION

with tab3:
    st.subheader("Predict Next Promotion Likelihood")
    st.markdown("### Input Employee Data")

    JobLevel = st.number_input("Job Level", min_value=1, max_value=5, value=2, key="promo_joblevel")
    TotalWorkingYears = st.number_input("Total Working Years", min_value=0, max_value=40, value=5, key="promo_totalworking")
    YearsInCurrentRole = st.number_input("Years in Current Role", min_value=0, max_value=40, value=2, key="promo_yearsincurrentrole")
    PerformanceRating = st.number_input("Performance Rating", min_value=1, max_value=4, value=3, key="promo_performance")
    Education = st.selectbox("Education Level", options=[1,2,3,4,5], key="promo_education")
    OverTimeFlag = st.selectbox("Overtime", options=[0,1], key="promo_overtime")
    MonthlyIncome = st.number_input("Monthly Income", min_value=0, value=50000, key="promo_monthlyincome")

    ExternalExperience = max(0, TotalWorkingYears - YearsAtCompany)
    IncomePerYearAtCompany = MonthlyIncome / (YearsAtCompany + 1)

    input_df = pd.DataFrame({
        "JobLevel":[JobLevel],
        "TotalWorkingYears":[TotalWorkingYears],
        "YearsInCurrentRole":[YearsInCurrentRole],
        "PerformanceRating":[PerformanceRating],
        "Education":[Education],
        "ExternalExperience":[ExternalExperience],
        "OverTimeFlag":[OverTimeFlag],
        "IncomePerYearAtCompany":[IncomePerYearAtCompany]
    })
    input_df = input_df.reindex(columns=X_promo.columns, fill_value=0)
    input_scaled = scaler_promo.transform(input_df)

    if st.button("Predict Next Promotion", key="promo_predict"):
        promotion_prob = rf_promo.predict_proba(input_scaled)[:,1][0]
        promotion_label = "Yes" if promotion_prob >= 0.5 else "No"
        st.write(f"Predicted Next Promotion: **{promotion_label}** (Probability: {promotion_prob:.2f})")


# Feature Importance for Attrition

st.subheader("Top Features Driving Attrition")
importances = pd.Series(best_rf_attr.feature_importances_, index=X_attr.columns).sort_values(ascending=False)[:10]
fig, ax = plt.subplots(figsize=(8,6))
sns.barplot(x=importances.values, y=importances.index, palette="coolwarm", ax=ax)
plt.title("Top 10 Features Driving Attrition")
st.pyplot(fig)

from sklearn.metrics import RocCurveDisplay

st.subheader("ROC Curve for Attrition Prediction")
fig, ax = plt.subplots(figsize=(6,6))
RocCurveDisplay.from_estimator(best_rf_attr, X_test_attr_scaled, y_test_attr, ax=ax)
st.pyplot(fig)





