# Krishi-Cure AI
Krishi-Cure AI is an intelligent, data-driven agricultural diagnostic application that helps farmers identify crop diseases, receive real-time weather alerts, and access automated advisory plans. Built with Streamlit, it combines a PyTorch ResNet-9 model for leaf anomaly detection with the Google Gemini 2.5 Flash API for structured remediation guidance. 

## Key Features

### Secure Authentication
- **Role-Based Access Control (RBAC):** Separate dashboards for Farmers and Administrators.
- **Secure Login:** SHA-256 password hashing for secure credential storage.
- **Persistent Sessions:** User context, location, and privileges remain available throughout the session.

### AI-Powered Intelligence
- **Automated Disease Detection:** Offline-capable PyTorch ResNet-9 CNN trained on the 38-class PlantVillage dataset.
- **Structured Remediation Advisory:** Google Gemini 2.5 Flash API with schema enforcement for localized remedies and safety plans.
- **Multilingual Localization:** Full interface support for English, Hindi (हिन्दी), and Telugu (తెలుగు).

### Interactive Dashboards
- **Agricultural Snapshot:** Real-time metrics for total scans, recent findings, and local weather variables.
- **Live Weather Integration:** Uses OpenWeatherMap API data to improve chemical safety recommendations.
- **Diagnostic History Ledger:** Searchable scan history with CSV export support.

### Admin Control Panel
- **System Overview Analytics:** Metrics for active profiles, total scans, and daily active users.
- **Outbreak Analytics:** Visual tracking of disease cases by type and location.
- **AI Model Management:** Hot-swap support for `.pth` model files without backend code changes.
- **Activity Logs:** Timestamped audit table for system actions and severities.

## System Architecture

```mermaid
graph TD
    U[User / Admin] --> L[Unified Login Interface]
    L --> R{Role?}
    R -->|Farmer| FD[Farmer Dashboard]
    R -->|Admin| AD[Admin Dashboard]

    subgraph F[Farmer Features]
        FD --> IU[Image Upload]
        FD --> W[Live Weather Intake]
        FD --> H[Historical Reports Ledger]
    end

    subgraph A[Admin Features]
        AD --> OA[Outbreak Disease Analytics]
        AD --> WM[AI Weights Hot-Swap Manager]
    end

    subgraph B[Core Backend]
        AG[Auth Gate - auth.py]
        DB[(SQLite Database - crop_doctor.db)]
        PT[PyTorch ResNet-9 Engine]
        G[Google Gemini 2.5 Flash API]
    end

    L -.-> AG
    FD --> AG
    AD --> AG
    AG --> DB
    IU --> PT
    PT --> G
    G --> DB
    H --> DB
    OA --> DB
    WM --> PT
```

### Architecture Breakdown
- **Entry & Gatekeeping Layer:** User/Admin enters through a unified login interface, then a role check routes them to the correct dashboard.
- **Dynamic Workspaces:** The Farmer side handles image upload, live weather, and history reports; the Admin side handles outbreak analytics and model management.
- **Core Backend Processing Layer:** Both dashboards connect to `auth.py` and the SQLite database, while image uploads flow into PyTorch and Gemini for diagnosis and advisory generation.

## Project Structure

```text
AI_CROP_DOCTOR/
├── .streamlit/
│   └── secrets.toml          # Encrypted local API credentials (Weather/Gemini)
├── dashboards/
│   ├── admin_dashboard.py    # Analytics dashboards and model weight manager
│   └── farmer_dashboard.py   # Core scanning station and localized reports
├── app.py                    # Main pipeline coordinator and computer vision engine
├── auth.py                   # Cryptographic access gates and route protection
├── database.py               # SQLite schema setup and event tracking
├── requirements.txt          # Python deployment dependencies
└── .gitignore                # System and privacy filter rules
```

## Installation & Setup

### Prerequisites
- Python 3.8 or higher.

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/Krishi-Cure-AI.git
cd Krishi-Cure-AI
```

### 2. Create a virtual environment
**Windows**
```bash
python -m venv venv
.\venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install streamlit torch torchvision pillow google-genai requests pandas pydantic
```

### 4. Add API credentials
Create a `.streamlit` folder in the project root, then add `secrets.toml`:

```toml
WEATHER_API_KEY = "your_openweathermap_api_key_here"
GEMINI_API_KEY = "your_gemini_api_key_here"
```

### 5. Run the application
```bash
streamlit run app.py
```

## First Run Initialization
On first launch, the application initializes the local SQLite database file (`crop_doctor.db`), configures default analytical schemas, and pre-seeds evaluator test accounts (`farmer123` / `admin123`). It also searches for `plantvillage_weights.pth` in the root directory and binds it to the neural network automatically. The app then opens in your browser at `http://localhost:8501`.

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.