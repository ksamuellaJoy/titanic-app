from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import joblib

# ---- Step 1: judul dan data ----------------------------------------

st.set_page_config(page_title="Titanic Survival", page_icon="🚢",
                   layout="wide")
st.title("Titanic Survival App")
st.write("Explore data penumpang Titanic, lalu prediksi apakah seseorang selamat.")
st.write("Made by Kezia Samuella Joyceline 10776022510024 for Data Science project.")

HERE = Path(__file__).parent


@st.cache_data  # CSV cukup dibaca sekali, tidak tiap rerun
def load_data():
    return pd.read_csv(HERE / "data" / "train.csv")


df = load_data()
st.write("Data penumpang Titanic:")
st.dataframe(df, hide_index=True, height=250)

COLORS = {"male": "#cfe8ff", "female": "#ffd6e7",
          "✅": "#d4f4dd", "❌": "#ffd9d6"}


def color_cell(value):
    return f"background-color: {COLORS[value]}; color: black"


table = df.assign(Survived=df["Survived"].map({1: "✅", 0: "❌"}))
styled = (table.style
          .map(color_cell, subset=["Sex", "Survived"])
          .format({"Age": "{:g}", "Fare": "{:.2f}"}, na_rep="-"))

st.write("**Versi easy to read**")
st.dataframe(styled, hide_index=True, height=250)
# ---- Step 2: metric dan chart --------------------------------------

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
    st.plotly_chart(px.bar(rate.reset_index(), x="Sex", y="Survived"))
    explain(why="Membandingkan peluang selamat laki-laki dan perempuan.",
            what=f"Perempuan {rate['female']:.0%} selamat, "
                 f"laki-laki {rate['male']:.0%}.",
            so_what="Sex kemungkinan jadi fitur penting untuk model.")

with tab_class:
    rate = df.groupby("Pclass")["Survived"].mean()
    st.plotly_chart(px.bar(rate.reset_index(), x="Pclass", y="Survived"))
    explain(why="Melihat apakah kelas tiket berhubungan dengan keselamatan.",
            what=f"Kelas 1: {rate[1]:.0%} selamat, "
                 f"kelas 3: {rate[3]:.0%}.",
            so_what="Pclass layak dipakai sebagai fitur.")

# ---- Step 4: form prediksi -----------------------------------------

st.header("Prediksi keselamatan")


@st.cache_resource  # model cukup di-load sekali
def load_model():
    return joblib.load(HERE / "models" / "titanic.joblib")


model = load_model()

with st.form("predict_form"):
    left, right = st.columns(2)
    pclass = left.selectbox("Kelas tiket", [1, 2, 3], index=None)
    sex = right.selectbox("Jenis kelamin", ["female", "male"], index=None)
    age = left.number_input("Umur (tahun)", min_value=0.0,
                            max_value=100.0, value=None, step=1.0, format="%g")
    fare = right.number_input("Harga tiket (pound)", min_value=0.0,
                              value=None)
    sibsp = left.number_input("Jumlah saudara/pasangan di kapal",
                              min_value=0, value=None, step=1)
    parch = right.number_input("Jumlah orang tua/anak di kapal",
                               min_value=0, value=None, step=1)
    embarked = left.selectbox(
        "Pelabuhan naik", ["C", "Q", "S"], index=None,
        help="C = Cherbourg, Q = Queenstown, S = Southampton")
    submitted = st.form_submit_button("Prediksi")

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
        st.write(f"Perkiraan peluang selamat menurut model: {chance:.0%}")