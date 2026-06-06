import streamlit as st
import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from database import init_db, log_system_action
from auth import init_session_kernel, authenticate_user, register_user, compute_hash
from dashboards.farmer_dashboard import render_farmer_portal
from dashboards.admin_dashboard import render_admin_portal

# Force complete initialization on system core components
st.set_page_config(page_title="Krishi-Cure AI", layout="wide", initial_sidebar_state="expanded")
init_db()
init_session_kernel()

# CSS injection to style core metrics, buttons, alerts, and fonts (Keeping Dark Theme UI compatibility)
st.markdown("""
    <style>
    .big-font { font-size:20px !important; font-weight: bold; }
    .warning-box { padding: 15px; border-radius: 8px; border-left: 5px solid #ffc107; margin-bottom: 15px; font-weight: 500; }
    .success-box { padding: 15px; border-radius: 8px; border-left: 5px solid #28a745; margin-top: 15px; font-weight: 500; }
    div.stButton > button:first-child { width: 100%; height: 48px; font-size: 16px; font-weight: bold; border-radius: 8px; background-color: #2e7d32; color: white; transition: 0.3s; }
    div.stButton > button:first-child:hover { background-color: #1b5e20; border-color: #1b5e20; }
    </style>
""", unsafe_allow_html=True)

# 38-Class PlantVillage Target Directory Array Mapping
PLANT_VILLAGE_CLASSES = [
    "Apple - Apple scab", "Apple - Black rot", "Apple - Cedar apple rust", "Apple - healthy",
    "Blueberry - healthy", "Cherry (including sour) - Powdery mildew", "Cherry (including sour) - healthy",
    "Corn (maize) - Cercospora leaf spot Gray leaf spot", "Corn (maize) - Common rust", 
    "Corn (maize) - Northern Leaf Blight", "Corn (maize) - healthy", "Grape - Black rot", 
    "Grape - Esca (Black Measles)", "Grape - Leaf blight (Isariopsis Leaf Spot)", "Grape - healthy",
    "Orange - Haunglongbing (Citrus greening)", "Peach - Bacterial spot", "Peach - healthy",
    "Pepper, bell - Bacterial spot", "Pepper, bell - healthy", "Potato - Early blight", 
    "Potato - Late blight", "Potato - healthy", "Raspberry - healthy", "Soybean - healthy",
    "Squash - Powdery mildew", "Strawberry - Leaf scorch", "Strawberry - healthy", 
    "Tomato - Bacterial spot", "Tomato - Early blight", "Tomato - Late blight", "Tomato - Leaf Mold",
    "Tomato - Septoria leaf spot", "Tomato - Spider mites Two-spotted spider mite", 
    "Tomato - Target Spot", "Tomato - Tomato Yellow Leaf Curl Virus", "Tomato - Tomato mosaic virus", "Tomato - healthy"
]

def ConvBlock(in_channels, out_channels, pool=False):
    layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
              nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
    if pool: layers.append(nn.MaxPool2d(4))
    return nn.Sequential(*layers)

class ResNet9(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, 64)
        self.conv2 = ConvBlock(64, 128, pool=True) 
        self.res1 = nn.Sequential(ConvBlock(128, 128), ConvBlock(128, 128))
        self.conv3 = ConvBlock(128, 256, pool=True) 
        self.conv4 = ConvBlock(256, 512, pool=True) 
        self.res2 = nn.Sequential(ConvBlock(512, 512), ConvBlock(512, 512))
        self.classifier = nn.Sequential(nn.MaxPool2d(4), nn.Flatten(), nn.Linear(512, num_classes))
        
    def forward(self, xb):
        out = self.conv1(xb)
        out = self.conv2(out)
        out = self.res1(out) + out
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.res2(out) + out
        return self.classifier(out)        

@st.cache_resource 
def load_plantvillage_cnn():
    """Compiles the ResNet-9 skeletal design and binds your offline weight matrices."""
    model = ResNet9(in_channels=3, num_classes=len(PLANT_VILLAGE_CLASSES))
    WEIGHTS_PATH = "plantvillage_weights.pth"
    if os.path.exists(WEIGHTS_PATH):
        try:
            model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=torch.device('cpu')))
            st.sidebar.success("🎯 ResNet-9 Model: Connected")
        except:
            st.sidebar.error("⚠️ ResNet-9 Core: Weights failed to bind")
    else:
        st.sidebar.warning("⚠️ ResNet-9 Core: Operating on baseline setup")
    model.eval()
    return model

vision_model = load_plantvillage_cnn()

def execute_image_prediction(image_data):
    """Transforms image inputs into unified spatial dimension tensors for network resolution."""
    image_data = image_data.convert("RGB")
    transform = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])
    tensor = transform(image_data).unsqueeze(0) 
    with torch.no_grad():
        outputs = vision_model(tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, class_idx = torch.max(probabilities, 0)
    return PLANT_VILLAGE_CLASSES[class_idx.item()], round(confidence.item() * 100, 2)

# Multilingual UI Dictionary Matrix Configuration Context
UI_TRANSLATIONS = {
    "English": {
        "title": "🌿 Krishi-Cure AI Crop Doctor", "step1": "📸 Step 1: Capture Crop Image",
        "file_label": "Take a photo of the infected plant leaf...", "step2": "📍 Step 2: Environmental Conditions",
        "city_label": "Enter your near-by Town/City:", "results_title": "### 📋 Diagnostic Results",
        "anomaly_label": "Detected Anomalies", "confidence_label": "Vision Classification Confidence",
        "warning_text": "⚠️ <b>AI Limitation Warning:</b> Visual structural confidence is low. Please request manual validation.",
        "spinner_vision": "Analyzing biological signatures with ResNet9...", "spinner_llm": "Gemini calculations ongoing...",
        "action_title": "🎯 Diagnostic Action Plan", "overview_lbl": "🌿 **Disease Overview**", "organic_lbl": "🍃 **Organic Remedies**",
        "weather_lbl": "⚠️ **Weather Advisory**", "chemical_lbl": "🧪 **Chemical Action (Safe Usage)**", "lang_summary": "🌐 Local Language Summary"
    },
    "Hindi": {
        "title": "🌿 कृषि-क्योर AI क्रॉप डॉक्टर", "step1": "📸 चरण 1: फसल की छवि कैप्चर करें",
        "file_label": "संक्रमित पौधे की पत्ती की एक तस्वीर लें...", "step2": "📍 चरण 2: पर्यावरणीय स्थितियाँ",
        "city_label": "अपने आस-पास का शहर दर्ज करें:", "results_title": "### 📋 नैदानिक परिणाम",
        "anomaly_label": "पाए गए रोग", "confidence_label": "विज़न वर्गीकरण सटीकता",
        "warning_text": "⚠️ <b>एआई सीमा चेतावनी:</b> विज़ुअल आत्मविश्वास कम है। कृपया अपने स्थानीय कृषि विस्तार से संपर्क करें।",
        "spinner_vision": "प्लांटविलेज सीएनएन मॉडल के साथ विश्लेषण किया जा रहा है...", "spinner_llm": "जेमिनी पर्यावरणीय मापदंडों की गणना कर रहा है...",
        "action_title": "🎯 नैदानिक कार्य योजना", "overview_lbl": "🌿 **रोग सिंहावलोकन**", "organic_lbl": "🍃 **जैविक उपचार**",
        "weather_lbl": "⚠️ **मौसम चेतावनी**", "chemical_lbl": "🧪 **रासायनिक कार्रवाई (सुरक्षित उपयोग)**", "lang_summary": "🌐 स्थानीय भाषा सारांश"
    },
    "Telugu": {
        "title": "🌿 లిరిషి-కూర్ AI క్రాప్ డాక్టర్", "step1": "📸 స్టెప్ 1: పంట ఆకు చిత్రాన్ని అప్‌లోడ్ చేయండి",
        "file_label": "తెగులు సోకిన మొక్క ఆకు ఫోటో తీయండి...", "step2": "📍 స్టెప్ 2: పర్యావరణ పరిస్థితులు",
        "city_label": "మీ సమీప పట్టణం/నగరం పేరు నమోదు చేయండి:", "results_title": "### 📋 వ్యాధి నిర్ధారణ ఫలితాలు",
        "anomaly_label": "గుర్తించిన తెగుళ్లు", "confidence_label": "విజన్ మోడల్ ఖచ్చితత్వం",
        "warning_text": "⚠️ <b>AI పరిమితి హెచ్చరిక:</b> విజన్ మోడల్ ఖచ్చితత్వం తక్కువగా ఉంది. రసాయన మందులు వాడకండి.",
        "spinner_vision": "ప్లాంట్ విలేజ్ CNN మోడల్ ద్వారా ఆకు పరిశీలించబడుతోంది...", "spinner_llm": "జెమినీ లెక్కిస్తోంది...",
        "action_title": "🎯 కార్యాచరణ ప్రణాళిక", "overview_lbl": "🌿 **వ్యాధి వివరాలు**", "organic_lbl": "🍃 **సేంద్రీయ నివారణలు**",
        "weather_lbl": "⚠️ **వాతావరణ సలహా**", "chemical_lbl": "🧪 **రసాయన చర్యలు (సురక్షిత వినియోగం)**", "lang_summary": "🌐 ప్రాంతీయ భాషా సారాంశం"
    }
}

# --- FARMER-FRIENDLY AUTHENTICATION INTERFACE GATEWAYS ---
if not st.session_state.authenticated:
    st.markdown("<h1 style='text-align: center; color: #2e7d32; font-weight: 700;'>🌿 Welcome to Krishi-Cure AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; font-size: 16px;'>Your Intelligent Crop Health Partner</p>", unsafe_allow_html=True)
    st.write("##")
    
    # Updated: "Select Security Access Protocol" -> "Choose an Option"
    # Updated: "Secure User Account Sign-In" / "New Profile Container Registration" -> "Login" / "Create Account"
    gate_selection = st.radio("Choose an Option:", ["Login", "Create Account"], horizontal=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if gate_selection == "Login":
            # Updated to friendly, welcoming terms
            st.write("### 🔑 Login to Your Account")
            u_in = st.text_input("Username")
            p_in = st.text_input("Password", type="password")
            
            # Updated: Terminology-heavy button -> "Login"
            if st.button("Login", use_container_width=True):
                if authenticate_user(u_in, p_in):
                    st.success("Successfully logged in! Opening your dashboard...")
                    st.rerun()
                else:
                    st.error("Login failed: Incorrect username or password.")
        else:
            # Updated to clear profile registration terms
            st.write("### 📝 Create New Account")
            reg_user = st.text_input("Choose Username")
            reg_pass = st.text_input("Create Password", type="password")
            reg_name = st.text_input("Full Name")
            reg_loc = st.text_input("City", value="Hyderabad")
            reg_role = st.selectbox("Select Role", ["Farmer", "Admin"])
            
            # Match internal value cases while presenting friendly labels
            role_internal = reg_role.lower()
            
            # Updated: Terminology-heavy button -> "Create Account"
            if st.button("Create Account", use_container_width=True):
                success, msg = register_user(reg_user, reg_pass, reg_name, reg_loc, role_internal)
                if success:
                    st.success("Account created successfully! Please select 'Login' above to continue.")
                else:
                    st.error(msg)
                    
    st.markdown("---")
    st.info("💡 **Demo Login Credentials **\n\n- **Farmer Account:** User: `farmer123` / Password: `farmer@2026` \n- **Admin Account:** User: `admin123` / Password: `admin@2026`")
    st.stop()

# --- VERIFIED AND SIGNED ROUTING LOGIC CHANNELS ---
current_active_user = st.session_state.user_info

with st.sidebar:
    st.markdown(f"### Welcome back, {current_active_user['name']} 👋")
    st.markdown(f"**Role:** `{current_active_user['role'].upper()}`")
    st.markdown("---")
    
    if current_active_user['role'] == 'farmer':
        interface_lang = st.selectbox("🌐 UI Language / भाषा / భాష", ["English", "Hindi", "Telugu"])
        text_translations = UI_TRANSLATIONS[interface_lang]
    else:
        st.write("⚙️ System Administration Terminal Active")
        
    if st.button("🔒 Logout", use_container_width=True):
        log_system_action(current_active_user['username'], "Logged out of the application.", "INFO")
        st.session_state.authenticated = False
        st.session_state.user_info = None
        st.rerun()

# Dynamic page assembly pipeline routing
if current_active_user['role'] == 'farmer':
    render_farmer_portal(current_active_user, text_translations, execute_image_prediction)
else:
    render_admin_portal(current_active_user)