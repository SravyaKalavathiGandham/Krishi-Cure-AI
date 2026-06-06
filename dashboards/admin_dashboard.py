import streamlit as st
import pandas as pd
import sqlite3
import os
import torch
from database import get_connection, fetch_admin_kpi_metrics, log_system_action

def render_admin_portal(user):
    """Compiles administrative operations management interface features."""
    st.title("🛠️ Admin Dashboard")
    st.caption("System Overview & Analytics")
    
    # Fetch KPI metrics from database helper
    kpis = fetch_admin_kpi_metrics()
    
    # 💡 SAFETY GUARD: If the database returns None or has an error, fall back gracefully
    if kpis is None:
        st.warning("⚠️ Database Initialization: Unable to fetch live metrics. Displaying default placeholders.")
        kpis = {
            'total_farmers': 0,
            'total_scans': 0,
            'dominant_disease': "No Scans Recorded Yet",
            'daily_active': 0
        }
    
    # Render metrics layout without risk of NoneType crashes
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Total Users", kpis['total_farmers'])
    with c2: st.metric("Total Scans", kpis['total_scans'])
    with c3: 
        # Added safety parsing in case dominant_disease is clean or missing delimiters
        disease_display = kpis['dominant_disease'].split(" - ")[-1] if " - " in kpis['dominant_disease'] else kpis['dominant_disease']
        st.metric("Most Detected Disease", disease_display)
    with c4: st.metric("Active Users Today", kpis['daily_active'])
    
    admin_tab_analytics, admin_tab_users, admin_tab_weights, admin_tab_logs = st.tabs([
        "📊 Disease Analytics", "👥 User Management", " 🤖 AI Model Management", "📜 Activity Logs"
    ])
    
    conn = get_connection()
    
    with admin_tab_analytics:
        st.write("### Disease Distribution Analysis")
        df_logs = pd.read_sql_query("SELECT * FROM scan_logs", conn)
        if not df_logs.empty:
            g1, g2 = st.columns(2)
            with g1:
                st.write("#### Disease Cases by Type")
                st.bar_chart(df_logs['crop_anomaly'].value_counts())
            with g2:
                st.write("#### Disease Cases by Location")
                st.bar_chart(df_logs['location'].value_counts())
                
            st.write("#### Complete Scan Records")
            st.dataframe(df_logs, use_container_width=True)
        else:
            st.info("Analytical tables are currently awaiting telemetry intake streams.")
            
    with admin_tab_users:
        st.write("### User Management")
        df_users = pd.read_sql_query("SELECT id, username, name, location, role, created_at FROM users", conn)
        st.dataframe(df_users, use_container_width=True)
        
        st.write("---")
        st.write("#### ⚠️ Delete User Account")
        target_uid = st.number_input("Enter User ID to Delete:", step=1, value=0)
        if st.button("🗑️ Delete User", use_container_width=True):
            if target_uid > 0:
                cursor = conn.cursor()
                cursor.execute("DELETE FROM users WHERE id = ?", (target_uid,))
                conn.commit()
                log_system_action(user['username'], f"Purged profile container row sequence ID: {target_uid}", "WARNING")
                st.success("✅ User account deleted successfully.")
                st.rerun()
                
    with admin_tab_weights:
        st.write("### 🚀 Upgrade AI Model")
        st.info("Upload trained AI model files (.pth) to update disease detection performance.")
        new_weight_binary = st.file_uploader("Select AI model file..", type=["pth", "pt"])
        if new_weight_binary is not None:
            if st.button("⚡ Apply New Model Weights", use_container_width=True):
                with open("plantvillage_weights.pth", "wb") as f:
                    f.write(new_weight_binary.getbuffer())
                log_system_action(user['username'], "Hot-swapped model core vision layer state dictionaries.", "CRITICAL")
                st.success("✅ AI model updated successfully. Please refresh the app to apply changes.")
                st.cache_resource.clear()
                
    with admin_tab_logs:
        st.write("### 📜 System Activity Logs")
        df_sys = pd.read_sql_query("SELECT * FROM system_logs ORDER BY id DESC LIMIT 100", conn)
        st.dataframe(df_sys, use_container_width=True)
        
    conn.close()