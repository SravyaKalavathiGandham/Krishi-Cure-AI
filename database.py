import sqlite3
import os
from datetime import datetime

DB_FILE = "crop_doctor.db"

def get_connection():
    """Establishes an isolated database connection context with thread-safe parameters."""
    return sqlite3.connect(DB_FILE, check_same_thread=False)

def init_db():
    """Initializes the database structure with synchronized analytical relational schemas."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # 1. Access Control Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            name TEXT NOT NULL,
            location TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'farmer',
            created_at TEXT NOT NULL
        )
    """)
    
    # 2. Synchronized Metric Diagnostic Transaction Logs
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scan_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            username TEXT NOT NULL,
            location TEXT NOT NULL,
            crop_anomaly TEXT NOT NULL,
            accuracy TEXT NOT NULL,
            temperature TEXT NOT NULL,
            humidity TEXT NOT NULL
        )
    """)
    
    # 3. Structural Integrity System Audit Logs
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS system_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            username TEXT NOT NULL,
            action TEXT NOT NULL,
            severity TEXT NOT NULL
        )
    """)
    
    # Core Seeding Process: Build default demonstration accounts safely
    cursor.execute("SELECT COUNT(*) FROM users")
    if cursor.fetchone()[0] == 0:
        import hashlib
        def hash_pass(pwd): return hashlib.sha256(pwd.encode()).hexdigest()
        
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute("INSERT INTO users (username, password, name, location, role, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                       ("farmer123", hash_pass("farmer@2026"), "Ramesh Kumar", "Hyderabad", "farmer", now))
        cursor.execute("INSERT INTO users (username, password, name, location, role, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                       ("admin123", hash_pass("admin@2026"), "System Administrator", "Delhi", "admin", now))
        conn.commit()
        
    conn.close()

def log_system_action(username, action, severity="INFO"):
    """Persists a standard systems diagnostic action item trace to storage."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT INTO system_logs (timestamp, username, action, severity) VALUES (?, ?, ?, ?)",
                   (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), username, action, severity))
    conn.commit()
    conn.close()

def fetch_admin_kpi_metrics():
    """Runs high-performance analytical aggregation operations for executive UI blocks."""
    conn = get_connection()
    cursor = conn.cursor()
    
    metrics = {}
    
    cursor.execute("SELECT COUNT(*) FROM users WHERE role = 'farmer'")
    metrics['total_farmers'] = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM scan_logs")
    metrics['total_scans'] = cursor.fetchone()[0]
    
    cursor.execute("SELECT crop_anomaly, COUNT(crop_anomaly) as c FROM scan_logs GROUP BY crop_anomaly ORDER BY c DESC LIMIT 1")
    res = cursor.fetchone()
    metrics['dominant_disease'] = res[0] if res else "N/A"
    
    cursor.execute("SELECT COUNT(DISTINCT(username)) FROM scan_logs WHERE timestamp LIKE ?", (f"{datetime.now().strftime('%Y-%m-%d')}%",))
    metrics['daily_active'] = cursor.fetchone()[0]
    
    conn.close()
    return metrics