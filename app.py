from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import joblib

# judulnyaaa

st.set_page_config(page_title="Titanic Survival", page_icon="🧭",
                   layout="wide")
st.title("Titanic Survival App")
st.write("Explore the Titanic passenger data, then predict whether someone survived.")
st.write("Made by Kezia Samuella Joyceline 1076022510024 for Data Science project.")

HERE = Path(__file__).parent


@st.cache_data  #csv bc 1x
def load_data():
    return pd.read_csv(HERE / "data" / "train.csv")


df = load_data()
st.write("**Titanic passenger data**")
st.dataframe(df, hide_index=True, height=250)

COLORS = {"male": "#dde6ee", "female": "#f2e1e1", #biar cantik
          "✓": "#e0e9dc", "✗": "#ecdad3"}


def color_cell(value):
    return f"background-color: {COLORS[value]}; color: black"


table = df.assign(Survived=df["Survived"].map({1: "✓", 0: "✗"})) #easy to read
styled = (table.style
          .map(color_cell, subset=["Sex", "Survived"])
          .format({"Age": "{:g}", "Fare": "{:.2f}"}, na_rep="-"))

st.write("**Easy-to-read version**")
st.dataframe(styled, hide_index=True, height=250)

# metric n chart

col1, col2, col3 = st.columns(3)
col1.metric("Passengers", len(df))
col2.metric("Survival rate", f"{df['Survived'].mean():.1%}")
col3.metric("Missing values", int(df.isna().sum().sum()))


def explain(why, what, so_what):
    st.info(f"**WHY this chart?** {why}\n\n"
            f"**WHAT it shows:** {what}\n\n"
            f"**SO WHAT?** {so_what}")


tab_sex, tab_class = st.tabs(["Survival by sex", "Survival by class"])

with tab_sex:
    rate = df.groupby("Sex")["Survived"].mean()
    st.plotly_chart(px.bar(rate.reset_index(), x="Sex", y="Survived",color_discrete_sequence=["#1b2f4e"]))
    explain(why="To compare the survival rates of men and women.",
            what=f"{rate['female']:.0%} of women survived, "
                 f"compared with {rate['male']:.0%} of men.",
            so_what="Sex is likely an important feature for the model.")

with tab_class:
    rate = df.groupby("Pclass")["Survived"].mean()
    st.plotly_chart(px.bar(rate.reset_index(), x="Pclass", y="Survived", color_discrete_sequence=["#1b2f4e"]))
    explain(why="To see whether ticket class is related to survival.",
            what=f"1st class: {rate[1]:.0%} survived, "
                 f"3rd class: {rate[3]:.0%}.",
            so_what="Pclass is worth using as a feature.")

#form prediksi 
st.header("Survival prediction")


@st.cache_resource  # model cukup di-load sekali
def load_model():
    return joblib.load(HERE / "models" / "titanic.joblib")


model = load_model()

with st.form("predict_form"):
    left, right = st.columns(2)
    pclass = left.selectbox("Ticket class", [1, 2, 3], index=None)
    sex = right.selectbox("Sex", ["female", "male"], index=None)
    age = left.number_input("Age (years)", min_value=0.0,
                            max_value=100.0, value=None, step=1.0, format="%g")
    fare = right.number_input("Ticket fare (pounds)", min_value=0.0,
                              value=None)
    sibsp = left.number_input("Number of siblings/spouses aboard",
                              min_value=0, value=None, step=1)
    parch = right.number_input("Number of parents/children aboard",
                               min_value=0, value=None, step=1)
    embarked = left.selectbox(
        "Port of embarkation", ["C", "Q", "S"], index=None,
        help="C = Cherbourg, Q = Queenstown, S = Southampton")
    submitted = st.form_submit_button("Predict")

if submitted:
    values = {"Pclass": pclass, "Sex": sex, "Age": age, "SibSp": sibsp,
              "Parch": parch, "Fare": fare, "Embarked": embarked}
    if None in values.values():
        st.error("Please fill in every field.")
    else:
        # samakan kolomnya dengan waktu training
        X_new = pd.get_dummies(pd.DataFrame([values]), dtype=int)
        X_new = X_new.reindex(columns=model.feature_names_in_,
                              fill_value=0)
        result = model.predict(X_new)[0]
        chance = model.predict_proba(X_new)[0][1]  # bonus
        if result == 1:
            st.success("Survived!")
        else:
            st.warning("Did not survive.")
        st.write(f"Estimated chance of survival: {chance:.0%}")