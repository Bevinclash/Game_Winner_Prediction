
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="PUBG Winner Predictor",
    page_icon="🎮",
    layout="wide"
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/pubg_winner_model.pkl")



import os
import urllib.request
import joblib
import streamlit as st

MODEL_URL = (
    "https://github.com/Bevinclash/Game_Winner_Prediction/"
    "releases/download/v1.0.0/pubg_winner_model.pkl"
)

MODEL_PATH = "models/pubg_winner_model.pkl"


@st.cache_resource
def load_model():

    os.makedirs("models", exist_ok=True)

    # Download actual model if missing or if Git LFS pointer exists
    needs_download = not os.path.exists(MODEL_PATH)

    if not needs_download:
        with open(MODEL_PATH, "rb") as f:
            header = f.read(100)

        if header.startswith(b"version https://git-lfs"):
            needs_download = True

    if needs_download:
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        except Exception as e:
            st.error(f"Model download failed: {e}")
            st.stop()

    # Verify downloaded file
    if os.path.getsize(MODEL_PATH) < 1_000_000:
        st.error("Downloaded model file is too small. Check GitHub Release.")
        st.stop()

    return joblib.load(MODEL_PATH)


model_bundle = load_model()
model = model_bundle["model"]
metrics = model_bundle["metrics"]


# ==========================================
# 3. SIDEBAR
# ==========================================

st.sidebar.title("🎮 PUBG Predictor")

st.sidebar.write(
    "Machine Learning application "
    "for PUBG player placement prediction."
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")

st.sidebar.write("Algorithm: Random Forest")
st.sidebar.write("Problem Type: Regression")
st.sidebar.write("Target: winPlacePerc")

st.sidebar.divider()

st.sidebar.caption(
    "Built using Python, Scikit-learn and Streamlit."
)

# ==========================================
# 4. MAIN HEADER
# ==========================================

st.title("🎮 PUBG Winner Prediction")

st.markdown(
    "### Predict player placement using Machine Learning"
)

st.caption(
    "Enter player performance statistics to estimate "
    "the final placement percentile."
)

st.success("Random Forest model loaded successfully!")

st.divider()

# ==========================================
# 5. MODEL PERFORMANCE
# ==========================================

st.subheader("📊 Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "R² Score",
    f"{metrics['R2 Score']:.4f}"
)

col2.metric(
    "MAE",
    f"{metrics['MAE']:.4f}"
)

col3.metric(
    "RMSE",
    f"{metrics['RMSE']:.4f}"
)

st.caption(
    "Metrics are from the 25,000-record test sample."
)

st.divider()

# ==========================================
# 6. PLAYER INPUT FORM
# ==========================================

st.subheader("👤 Player Performance Statistics")

match_types = [
    'crashfpp',
    'crashtpp',
    'duo',
    'duo-fpp',
    'flarefpp',
    'flaretpp',
    'normal-duo',
    'normal-duo-fpp',
    'normal-solo',
    'normal-solo-fpp',
    'normal-squad',
    'normal-squad-fpp',
    'solo',
    'solo-fpp',
    'squad',
    'squad-fpp'
]

with st.form("player_input_form"):

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("#### ⚔️ Combat Statistics")

        assists = st.number_input("Assists", 0, value=1)
        boosts = st.number_input("Boosts", 0, value=2)
        damageDealt = st.number_input(
            "Damage Dealt", 0.0, value=250.0
        )
        DBNOs = st.number_input("DBNOs", 0, value=1)
        headshotKills = st.number_input(
            "Headshot Kills", 0, value=1
        )
        kills = st.number_input("Kills", 0, value=3)
        killStreaks = st.number_input(
            "Kill Streaks", 0, value=1
        )
        longestKill = st.number_input(
            "Longest Kill", 0.0, value=50.0
        )

    with col2:

        st.markdown("#### 🏆 Match Statistics")

        killPlace = st.number_input(
            "Kill Place", 1, value=30
        )
        killPoints = st.number_input(
            "Kill Points", value=1000
        )
        matchDuration = st.number_input(
            "Match Duration", 0, value=1800
        )
        matchType = st.selectbox(
            "Match Type", match_types
        )
        maxPlace = st.number_input(
            "Max Place", 1, value=50
        )
        rankPoints = st.number_input(
            "Rank Points", value=1000
        )
        winPoints = st.number_input(
            "Win Points", value=1000
        )
        heals = st.number_input("Heals", 0, value=2)

    with col3:

        st.markdown("#### 🚗 Movement Statistics")

        revives = st.number_input("Revives", 0, value=1)
        rideDistance = st.number_input(
            "Ride Distance", 0.0, value=500.0
        )
        roadKills = st.number_input("Road Kills", 0, value=0)
        swimDistance = st.number_input(
            "Swim Distance", 0.0, value=0.0
        )
        teamKills = st.number_input("Team Kills", 0, value=0)
        vehicleDestroys = st.number_input(
            "Vehicle Destroys", 0, value=0
        )
        walkDistance = st.number_input(
            "Walk Distance", 0.0, value=2000.0
        )
        weaponsAcquired = st.number_input(
            "Weapons Acquired", 0, value=4
        )

        numGroups = st.number_input(
            "Number of Groups", 1, value=25
        )

    st.divider()

    predict_button = st.form_submit_button(
        "🔮 Predict Player Placement",
        use_container_width=True,
        type="primary"
    )

# ==========================================
# 7. PREDICTION
# ==========================================

if predict_button:
    # Input validation

    if headshotKills > kills:
        st.error("Headshot kills cannot exceed total kills.")

    elif killStreaks > kills:
        st.error("Kill streaks cannot exceed total kills.")

    elif killPlace > maxPlace:
        st.error("Kill place cannot exceed max place.")

    elif numGroups > maxPlace:
        st.error("Number of groups cannot exceed max place.")

    else:
    # Keep your existing input_data creation
    # and prediction code here

        input_data = pd.DataFrame([{
        'assists': assists,
        'boosts': boosts,
        'damageDealt': damageDealt,
        'DBNOs': DBNOs,
        'headshotKills': headshotKills,
        'heals': heals,
        'killPlace': killPlace,
        'killPoints': killPoints,
        'kills': kills,
        'killStreaks': killStreaks,
        'longestKill': longestKill,
        'matchDuration': matchDuration,
        'matchType': matchType,
        'maxPlace': maxPlace,
        'numGroups': numGroups,
        'rankPoints': rankPoints,
        'revives': revives,
        'rideDistance': rideDistance,
        'roadKills': roadKills,
        'swimDistance': swimDistance,
        'teamKills': teamKills,
        'vehicleDestroys': vehicleDestroys,
        'walkDistance': walkDistance,
        'weaponsAcquired': weaponsAcquired,
        'winPoints': winPoints
    }])

    input_data = input_data[
        model_bundle['feature_columns']
    ]

    prediction = model.predict(input_data)[0]

    prediction = max(0.0, min(1.0, prediction))

    # Display prediction

    st.divider()

    st.subheader("🎯 Prediction Result")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.metric(
            "Predicted Placement Score",
            f"{prediction:.2%}"
        )

    with result_col2:

        st.metric(
            "Model Used",
            model_bundle['best_model_name']
        )

    st.progress(float(prediction))

    st.info(
        "This is an estimated placement percentile, "
        "not a calibrated probability of winning."
    )

# ==========================================
# 8. FOOTER
# ==========================================

st.divider()

st.caption(
    "PUBG Winner Prediction | Machine Learning Project"
)
