import streamlit as st
import pandas as pd
import requests
import datetime
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title="Прогноз опадів ML")
st.title("Прототип ML-сервісу прогнозування опадів")
if "model" not in st.session_state:
    st.session_state.model = None
if "features" not in st.session_state:
    st.session_state.features = ['temperature_2m_max', 'temperature_2m_min', 'windspeed_10m_max']

st.header("1. Отримання даних з Open-Meteo")

col1, col2 = st.columns(2)
with col1:
    lat = st.number_input("Широта (Latitude)", value=50.45) 
    start_date = st.date_input("Дата початку", datetime.date(2023, 1, 1))
with col2:
    lon = st.number_input("Довгота (Longitude)", value=30.52)
    end_date = st.date_input("Дата кінця", datetime.date(2024, 1, 1))

if st.button("Отримати дані з Open-Meteo"):
    with st.spinner("Завантаження даних..."):
        url = f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,rain_sum,windspeed_10m_max&timezone=auto"
        response = requests.get(url)
        
        if response.status_code == 200:
            data = response.json()
            df = pd.DataFrame(data['daily'])
            df.to_csv("weather_daily.csv", index=False)
            st.success("Дані успішно завантажено та збережено у 'weather_daily.csv'!")
            st.dataframe(df.head())
        else:
            st.error("Помилка при завантаженні даних. Перевірте параметри.")

st.header("2. Навчання ML-моделі")
st.write("Модель: **Random Forest Classifier**")

if st.button("Навчити модель"):
    try:
        df = pd.read_csv("weather_daily.csv")
        df = df.dropna() 

        df['precipitation_class'] = (df['precipitation_sum'] > 0).astype(int)

        X = df[st.session_state.features]
        y = df['precipitation_class']

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        st.session_state.model = model

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        
        st.success("✅ Модель успішно навчено!")
        st.write(f"**Точність (Accuracy):** {acc:.2f}")
        
        with st.expander("Детальні метрики (Classification Report)"):
            report = classification_report(y_test, y_pred, target_names=['Без опадів (0)', 'Опади (1)'])
            st.text(report)
            
    except FileNotFoundError:
        st.error("Файл 'weather_daily.csv' не знайдено. Спочатку завантажте дані (Крок 1).")

st.header("3. Прогноз опадів на обраний день")

st.write("Введіть погодні умови для прогнозування опадів:")
col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    input_t_max = st.number_input("Макс. температура (°C)", value=15.0)
with col_f2:
    input_t_min = st.number_input("Мін. температура (°C)", value=8.0)
with col_f3:
    input_wind = st.number_input("Швидкість вітру (км/год)", value=12.0)

if st.button("Зробити прогноз"):
    if st.session_state.model is not None:

        input_data = pd.DataFrame([[input_t_max, input_t_min, input_wind]], columns=st.session_state.features)
 
        prediction = st.session_state.model.predict(input_data)[0]
        probabilities = st.session_state.model.predict_proba(input_data)[0]
        
        prob_rain = probabilities[1] * 100
        
        if prediction == 1:
            st.error(f"**Очікуються опади!** (Ймовірність опадів = {prob_rain:.1f}%)")
        else:
            st.success(f"**Опадів не очікується.** (Ймовірність опадів = {prob_rain:.1f}%)")
    else:
        st.warning("Спочатку потрібно навчити модель (Крок 2)!")