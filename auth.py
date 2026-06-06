import streamlit as st
import hashlib
from datetime import datetime
import sqlite3
from database import get_connection, log_system_action

def compute_hash(password: str) -> str:
    """Returns a deterministic SHA-256 payload from a plaintext key string."""
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, password, name, location, role="farmer") -> tuple:
    """Validates parameters and registers a user inside the access control management engine."""
    if not username or not password or not name or not location:
        return False, "All fields are strictly required."
        
    if len(password) < 6:
        return False, "Password security compliance threshold requires at least 6 characters."
        
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
        if cursor.fetchone():
            return False, "Username allocation collision. This profile name is already taken."
            
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute("""
            INSERT INTO users (username, password, name, location, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (username, compute_hash(password), name, location, role, now))
        conn.commit()
        log_system_action(username, f"Registered new user account with privileges: {role}", "INFO")
        return True, "Profile container compiled successfully!"
    except sqlite3.Error as e:
        return False, f"Database transaction barrier: {e}"
    finally:
        conn.close()

def authenticate_user(username, password) -> bool:
    """Validates user credentials against the hashed database values."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT username, name, location, role FROM users WHERE username = ? AND password = ?", 
                   (username, compute_hash(password)))
    user = cursor.fetchone()
    conn.close()
    
    if user:
        st.session_state.authenticated = True
        st.session_state.user_info = {"username": user[0], "name": user[1], "location": user[2], "role": user[3]}
        log_system_action(username, "User authenticated via secure login gate.", "INFO")
        return True
    return False

def init_session_kernel():
    """Establishes safe memory addresses for runtime validation contexts."""
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
        st.session_state.user_info = None

def enforce_route_protection(required_role: str):
    """Halts execution if the user's role does not match the page's access requirements."""
    init_session_kernel()
    if not st.session_state.authenticated or st.session_state.user_info['role'] != required_role:
        st.error("🔒 Security Escalation Intercept: Unauthorized Access Protocol.")
        st.stop()