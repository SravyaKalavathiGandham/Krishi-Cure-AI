import streamlit as st
from PIL import Image
import google.genai as genai
import requests
import json
import os
import pandas as pd
from datetime import datetime
from pydantic import BaseModel
from database import get_connection, log_system_action

class CropAdvisory(BaseModel):
    disease_overview: str
    organic_remedies: str
    chemical_remedies: str
    weather_safety_analysis: str
    hindi_translation_summary: str
    telugu_translation_summary: str

def fetch_weather(city_name):
    """Queries live meteorological parameters via OpenWeatherMap API layers."""
    try:
        API_KEY = st.secrets["WEATHER_API_KEY"]
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city_name}&appid={API_KEY}&units=metric"
        res = requests.get(url, timeout=5).json()
        if res.get("cod") == 200:
            return {"temp": f"{res['main']['temp']}°C", "humidity": f"{res['main']['humidity']}%",
                    "rain": "High" if "rain" in res else "Low/None", "wind": f"{round(res['wind']['speed']*3.6,1)} km/h"}
    except: pass
    return {"temp": "30°C", "humidity": "55%", "rain": "Low", "wind": "12 km/h"}

def render_farmer_portal(user, text, vision_prediction_fn):
    """Compiles and builds the core interactive Farmer user experience."""
    st.markdown(f"<h2>{text['title']} - Farmer Portal 🌾</h2>", unsafe_allow_html=True)
    
    weather = fetch_weather(user['location'])
    
    # 📊 Live Transaction KPI Metrics Panel
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*), crop_anomaly, timestamp FROM scan_logs WHERE username = ? ORDER BY id DESC", (user['username'],))
    scan_count_res = cursor.fetchone()
    total_farmer_scans = scan_count_res[0] if scan_count_res else 0
    recent_scan_name = scan_count_res[1] if scan_count_res and scan_count_res[1] else "No records"
    conn.close()
    
    k1, k2, k3, k4 = st.columns(4)
    with k1: st.metric("👨‍🌾 User Profile", user['name'])
    with k2: st.metric("📸 Your Total Scans", total_farmer_scans)
    with k3: st.metric("🌾 Recent Finding", recent_scan_name.split(" - ")[-1])
    with k4: st.metric("🌦️ Temperature Local", weather['temp'])
    
    # Navigation Workspace Tabs
    tab_scan, tab_history, tab_profile = st.tabs(["🔍 Crop Disease Scanner", "💾 Scan History", "👤 My Profile"])
    
    with tab_scan:
        st.write(f"### {text['step1']}")
        uploaded_file = st.file_uploader(text["file_label"], type=["jpg", "jpeg", "png"])
        
        st.write(f"### {text['step2']}")
        active_city = st.text_input(text["city_label"], user['location'])
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Diagnostic Specimen Target Frame", use_container_width=True)
            
            if st.button("🌾 Check Plant Health", use_container_width=True):
                with st.spinner(text["spinner_vision"]):
                    predicted_anomaly, confidence = vision_prediction_fn(image)
                
                clean_name = predicted_anomaly.replace("___", " - ").replace("_", " ")
                st.markdown(f"### {text['results_title']}")
                st.metric(text["anomaly_label"], clean_name)
                st.metric(text["confidence_label"], f"{confidence}%")
                
                if confidence < 75.0:
                    st.markdown(f'<div class="warning-box">{text["warning_text"]}</div>', unsafe_allow_html=True)
                else:
                    # Persist record locally inside SQLite
                    conn = get_connection()
                    cursor = conn.cursor()
                    cursor.execute("""
                        INSERT INTO scan_logs (timestamp, username, location, crop_anomaly, accuracy, temperature, humidity)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), user['username'], active_city, clean_name, f"{confidence}%", weather['temp'], weather['humidity']))
                    conn.commit()
                    conn.close()
                    
                    # Compute Gemini Reasoning Synthesis Output
                    GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", "")
                    if GEMINI_API_KEY:
                        with st.spinner(text["spinner_llm"]):
                            try:
                                client = genai.Client(api_key=GEMINI_API_KEY)
                                prompt = f"Analyze plant pathology context {clean_name} under environmental profile {weather}."
                                response = client.models.generate_content(
                                    model='gemini-2.5-flash', contents=prompt,
                                    config={'response_mime_type': 'application/json', 'response_schema': CropAdvisory}
                                )
                                data = json.loads(response.text)
                                
                                st.markdown(f"### {text['action_title']}")
                                c1, c2 = st.columns(2)
                                with c1:
                                    st.info(f"{text['overview_lbl']}\n\n{data['disease_overview']}")
                                    st.success(f"{text['organic_lbl']}\n\n{data['organic_remedies']}")
                                with c2:
                                    st.warning(f"{text['weather_lbl']}\n\n{data['weather_safety_analysis']}")
                                    st.error(f"{text['chemical_lbl']}\n\n{data['chemical_remedies']}")
                                    
                                st.subheader(text["lang_summary"])
                                l_en, l_hi, l_te = st.tabs(["English Report", "हिन्दी Advisory", "తెలుగు సలహా"])
                                with l_en: st.write(data['disease_overview'])
                                with l_hi: st.write(data['hindi_translation_summary'])
                                with l_te: st.write(data['telugu_translation_summary'])
                            except Exception as e:
                                st.error(f"Reasoning layer connectivity latency detected: {e}")
                                
    with tab_history:
        st.write("### 📜 Your Scan History ")
        conn = get_connection()
        df = pd.read_sql_query("SELECT timestamp, location, crop_anomaly, accuracy, temperature, humidity FROM scan_logs WHERE username = ? ORDER BY id DESC", conn, params=(user['username'],))
        conn.close()
        if not df.empty:
            st.dataframe(df, use_container_width=True)
            st.download_button("📥 Export Crop Reports", df.to_csv(index=False), "my_diagnostic_history.csv", "text/csv", use_container_width=True)
        else:
            st.info("No scan logs found.")
            
    with tab_profile:
        st.write("### Profile Information")
        st.markdown(f"""
        - **Username:** `{user['username']}`
        - **Full Name:** `{user['name']}`
        - **City:** `{user['location']}`
        - **Role:** `FARMER`
        """)