import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# Page configuration
st.set_page_config(
    page_title="Heart Disease Detective System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: bold;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4B4BFF;
        margin-top: 1.5rem;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: rgba(28, 131, 225, 0.1);
        border: 1px solid rgba(28, 131, 225, 0.3);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: rgba(255, 193, 7, 0.1);
        border: 1px solid rgba(255, 193, 7, 0.5);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #ffc107;
    }
    .success-box {
        background-color: rgba(40, 167, 69, 0.1);
        border: 1px solid rgba(40, 167, 69, 0.3);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #28a745;
    }
    .danger-box {
        background-color: rgba(220, 53, 69, 0.1);
        border: 1px solid rgba(220, 53, 69, 0.3);
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #dc3545;
    }
    </style>
""", unsafe_allow_html=True)


# Load real heart disease dataset from Kaggle/UCI
@st.cache_data
def load_heart_disease_data():
    """
    Load heart disease dataset from CSV file.
    Supports multiple common formats from Kaggle/UCI.
    """

    # Common filenames for heart disease datasets
    possible_files = [
        'heart.csv',
        'heart_disease.csv',
        'heart_cleveland_upload.csv',
        'processed.cleveland.data',
        'heart_statlog_cleveland_hungary_final.csv',
        'data/heart.csv',
        '../heart.csv'
    ]

    df = None
    loaded_file = None

    # Try to find and load the dataset
    for filename in possible_files:
        if os.path.exists(filename):
            try:
                df = pd.read_csv(filename)
                loaded_file = filename
                break
            except Exception as e:
                continue

    # If no file found, use fallback sample data
    if df is None:
        st.sidebar.warning("⚠️ No Kaggle dataset found in current directory")
        st.sidebar.info("📥 To use real data:")
        st.sidebar.markdown("""
        1. Download from [Kaggle](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
        2. Save as `heart.csv` in the same folder as this app
        3. Restart the app
        """)
        st.sidebar.info("🔄 Currently using sample data for demonstration")
        return generate_sample_data(), "Sample Data"

    # Standardize column names
    column_mapping = {
        'cp': 'chest_pain_type',
        'trestbps': 'resting_bp',
        'chol': 'cholesterol',
        'fbs': 'fasting_blood_sugar',
        'restecg': 'resting_ecg',
        'thalach': 'max_heart_rate',
        'thalch': 'max_heart_rate',
        'exang': 'exercise_angina',
        'oldpeak': 'oldpeak',
        'slope': 'slope',
        'ca': 'ca',
        'thal': 'thal',
        'num': 'target',
        'condition': 'target',
        'output': 'target',
        'heart disease': 'target'
    }

    df.columns = df.columns.str.lower().str.strip()
    df = df.rename(columns=column_mapping)

    if 'target' in df.columns:
        df['target'] = (df['target'] > 0).astype(int)

    required_cols = ['age', 'sex', 'chest_pain_type', 'resting_bp', 'cholesterol',
                     'fasting_blood_sugar', 'resting_ecg', 'max_heart_rate',
                     'exercise_angina', 'oldpeak', 'slope', 'ca', 'thal', 'target']

    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        st.sidebar.error(f"❌ Dataset missing columns: {missing_cols}")
        st.sidebar.info("🔄 Using sample data instead")
        return generate_sample_data(), "Sample Data"

    df = df[required_cols]
    initial_rows = len(df)
    df = df.dropna()
    df = df[df['resting_bp'] > 0]
    df = df[df['cholesterol'] > 0]
    df = df[(df['age'] >= 20) & (df['age'] <= 100)]

    # final_rows = len(df)

    # st.sidebar.success(f"✅ Loaded REAL Kaggle Data!")
    # st.sidebar.metric("Dataset", loaded_file)
    # st.sidebar.metric("Total Records", f"{final_rows:,}")
    # if initial_rows != final_rows:
    #     st.sidebar.info(f"🧹 Cleaned {initial_rows - final_rows} invalid records")

    return df, f"Real Data ({loaded_file})"


def generate_sample_data(n_samples=1000):
    """Generate synthetic data for demonstration"""
    np.random.seed(42)

    data = {
        'age': np.random.randint(30, 80, n_samples),
        'sex': np.random.choice([0, 1], n_samples),
        'chest_pain_type': np.random.choice([0, 1, 2, 3], n_samples),
        'resting_bp': np.random.randint(90, 200, n_samples),
        'cholesterol': np.random.randint(150, 400, n_samples),
        'fasting_blood_sugar': np.random.choice([0, 1], n_samples),
        'resting_ecg': np.random.choice([0, 1, 2], n_samples),
        'max_heart_rate': np.random.randint(70, 200, n_samples),
        'exercise_angina': np.random.choice([0, 1], n_samples),
        'oldpeak': np.random.uniform(0, 6, n_samples),
        'slope': np.random.choice([0, 1, 2], n_samples),
        'ca': np.random.choice([0, 1, 2, 3, 4], n_samples),
        'thal': np.random.choice([0, 1, 2, 3], n_samples),
    }

    df = pd.DataFrame(data)

    risk_score = (
            (df['age'] > 55) * 0.2 +
            (df['sex'] == 1) * 0.15 +
            (df['chest_pain_type'] > 1) * 0.15 +
            (df['resting_bp'] > 140) * 0.1 +
            (df['cholesterol'] > 240) * 0.15 +
            (df['fasting_blood_sugar'] == 1) * 0.05 +
            (df['max_heart_rate'] < 120) * 0.1 +
            (df['exercise_angina'] == 1) * 0.1 +
            np.random.uniform(0, 0.3, n_samples)
    )

    df['target'] = (risk_score > 0.5).astype(int)
    return df


# IMPROVED: Train model with regularization to prevent overfitting
@st.cache_resource
def train_model(df):
    X = df.drop('target', axis=1)
    y = df['target']

    # Larger test set and stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,  # 30% for testing
        random_state=42,
        stratify=y  # Maintain class distribution
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # REGULARIZED MODEL - Prevents overfitting
    model = RandomForestClassifier(
        n_estimators=50,  # Fewer trees
        max_depth=4,  # Shallower trees (was 10)
        min_samples_split=15,  # More samples needed to split
        min_samples_leaf=7,  # More samples in leaf nodes
        max_features='sqrt',  # Use subset of features
        random_state=42,
        class_weight='balanced'  # Handle class imbalance
    )
    model.fit(X_train_scaled, y_train)

    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)

    # Metrics
    test_accuracy = accuracy_score(y_test, y_pred)

    # Check for overfitting
    y_train_pred = model.predict(X_train_scaled)
    train_accuracy = accuracy_score(y_train, y_train_pred)

    # Calculate overfitting gap
    overfitting_gap = train_accuracy - test_accuracy

    # Cross-validation score (more reliable metric)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()

    # ROC-AUC score
    roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])

    return {
        'model': model,
        'scaler': scaler,
        'test_accuracy': test_accuracy,
        'train_accuracy': train_accuracy,
        'overfitting_gap': overfitting_gap,
        'cv_mean': cv_mean,
        'cv_std': cv_std,
        'roc_auc': roc_auc,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }


# Main app
def main():
    st.markdown('<p class="main-header">❤️ Heart Disease Detective System 🔍</p>', unsafe_allow_html=True)

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Home", "Risk Assessment", "Data Analytics", "Model Evaluation", "About"])

    #st.sidebar.markdown("---")
    #st.sidebar.title("Data Source")

    df, data_source = load_heart_disease_data()
    results = train_model(df)

    # if "Real Data" in data_source:
    #     st.sidebar.success(f"📊 Using: {data_source}")
    # else:
    #     st.sidebar.warning(f"📊 Using: {data_source}")

    if page == "Home":
        show_home_page(results, data_source, len(df))
    elif page == "Risk Assessment":
        show_risk_assessment(results['model'], results['scaler'])
    elif page == "Data Analytics":
        show_analytics(df, results, data_source)
    elif page == "Model Evaluation":
        show_model_evaluation(results, df)
    elif page == "About":
        show_about_page()


def show_home_page(results, data_source, num_records):
    st.markdown('<p class="sub-header">Welcome to the Heart Disease Detection System</p>', unsafe_allow_html=True)

    # Hero section with key info
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        ### 🫀 AI-Powered Heart Disease Risk Assessment

        This system uses machine learning to predict heart disease risk based on clinical parameters.
        Get instant risk assessment and understand the key factors affecting heart health.

        **How it works:**
        1. 📝 Enter your health parameters in the Risk Assessment page
        2. 🤖 Our ML model analyzes 13 clinical features
        3. 📊 Get instant results with personalized insights
        4. 📈 Explore data patterns in the Analytics section
        """)

    with col2:
        st.success(f"""
        ### 📊 System Status

        **Model Accuracy:** {results['test_accuracy'] * 100:.1f}%  
        **Dataset:** {data_source}  
        **Records:** {num_records:,} patients  
        **Status:** {'✅ Ready' if results['test_accuracy'] > 0.75 else '⚠️ Training'}
        """)

    st.markdown("---")

    # Quick stats
    st.markdown("### 📈 Quick Statistics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Heart Disease Cases",
            value=f"{int(num_records * 0.54):,}",
            help="Approximate disease cases in dataset"
        )

    with col2:
        st.metric(
            label="Features Analyzed",
            value="13",
            help="Clinical parameters used for prediction"
        )

    with col3:
        st.metric(
            label="Prediction Speed",
            value="< 1s",
            help="Real-time risk assessment"
        )

    with col4:
        accuracy_icon = "🎯" if results['test_accuracy'] > 0.85 else "✅" if results['test_accuracy'] > 0.75 else "⚠️"
        st.metric(
            label="Model Quality",
            value=f"{accuracy_icon} {results['test_accuracy'] * 100:.0f}%",
            help="Prediction accuracy on test data"
        )

    st.markdown("---")

    # Features section
    st.markdown("### 🔍 What We Analyze")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        **📋 Demographics**
        - Age
        - Sex

        **💓 Vital Signs**
        - Resting Blood Pressure
        - Maximum Heart Rate
        - ST Depression
        """)

    with col2:
        st.markdown("""
        **🧪 Lab Results**
        - Cholesterol Level
        - Fasting Blood Sugar
        - Thalassemia Status

        **🏥 Clinical Tests**
        - Chest Pain Type
        - Resting ECG
        """)

    with col3:
        st.markdown("""
        **🏃 Exercise Tests**
        - Exercise Induced Angina
        - ST Segment Slope
        - Major Vessels Count
        """)

    st.markdown("---")

    # Getting started guide
    st.markdown("### 🚀 Getting Started")

    col1, col2 = st.columns(2)

    with col1:
        st.info("""
        **For Users:**
        1. Go to **Risk Assessment** page
        2. Enter your health parameters
        3. Click **Analyze Risk**
        4. Review your results and risk factors
        """)

    with col2:
        st.info("""
        **For Researchers:**
        1. Check **Data Analytics** for insights
        2. View **Model Evaluation** for metrics
        3. Explore feature importance
        4. Analyze patient patterns
        """)

    # Important disclaimer
    st.markdown("---")
    st.warning("""
    ### ⚠️ Important Medical Disclaimer

    This tool is for **educational and informational purposes only**. It should **NOT** be used for:
    - Medical diagnosis
    - Treatment decisions
    - Replacing professional medical advice

    **Always consult with a qualified healthcare provider** for any medical concerns or before making health-related decisions.

    **Emergency:** If you experience chest pain, shortness of breath, or other heart-related symptoms, call emergency services immediately!
    """)

    # Heart health tips
    st.markdown("---")
    st.markdown("### 💡 Heart Health Tips")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Lifestyle Modifications:**
        - 🏃 Regular exercise (150 min/week)
        - 🥗 Heart-healthy diet (fruits, vegetables, whole grains)
        - ⚖️ Maintain healthy weight (BMI 18.5-24.9)
        - 😴 Adequate sleep (7-9 hours/night)
        - 🧘 Stress management (meditation, yoga)
        """)

    with col2:
        st.markdown("""
        **Medical Management:**
        - 🏥 Regular health check-ups
        - 💊 Take medications as prescribed
        - 📊 Monitor blood pressure regularly
        - 🩺 Control cholesterol levels
        - 🚭 Avoid smoking and limit alcohol
        """)


def show_risk_assessment(model, scaler):
    st.markdown('<p class="sub-header">🔬 Heart Disease Risk Assessment</p>', unsafe_allow_html=True)

    st.info(
        "💡 **Tip:** Enter your health parameters below to get an instant heart disease risk assessment. All fields are required for accurate prediction.")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 20, 100, 50)
        sex = st.selectbox("Sex", ["Female", "Male"])
        sex_val = 1 if sex == "Male" else 0

        chest_pain = st.selectbox("Chest Pain Type",
                                  ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"])
        chest_pain_val = ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"].index(chest_pain)

        resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, 120)
        cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 600, 200)
        fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["No", "Yes"])
        fasting_bs_val = 1 if fasting_bs == "Yes" else 0

        resting_ecg = st.selectbox("Resting ECG Results",
                                   ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"])
        resting_ecg_val = ["Normal", "ST-T Wave Abnormality", "Left Ventricular Hypertrophy"].index(resting_ecg)

    with col2:
        max_hr = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150)
        exercise_angina = st.selectbox("Exercise Induced Angina", ["No", "Yes"])
        exercise_angina_val = 1 if exercise_angina == "Yes" else 0

        oldpeak = st.number_input("ST Depression (Oldpeak)", 0.0, 10.0, 1.0, 0.1)

        slope = st.selectbox("Slope of Peak Exercise ST Segment",
                             ["Upsloping", "Flat", "Downsloping"])
        slope_val = ["Upsloping", "Flat", "Downsloping"].index(slope)

        ca = st.selectbox("Number of Major Vessels (0-4)", [0, 1, 2, 3, 4])

        thal = st.selectbox("Thalassemia", ["Normal", "Fixed Defect", "Reversible Defect", "Unknown"])
        thal_val = ["Normal", "Fixed Defect", "Reversible Defect", "Unknown"].index(thal)

    if st.button("🔍 Analyze Risk", type="primary"):
        input_data = np.array([[age, sex_val, chest_pain_val, resting_bp, cholesterol,
                                fasting_bs_val, resting_ecg_val, max_hr, exercise_angina_val,
                                oldpeak, slope_val, ca, thal_val]])

        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0]

        st.markdown("---")
        st.markdown('<p class="sub-header">📊 Analysis Results</p>', unsafe_allow_html=True)

        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            if prediction == 1:
                st.error(f"""
                ### ⚠️ High Risk Detected
                **Risk Level:** {probability[1] * 100:.1f}%

                Please consult with a healthcare professional for proper evaluation.
                """)
            else:
                st.success(f"""
                ### ✅ Low Risk Detected
                **Risk Level:** {probability[1] * 100:.1f}%

                Continue maintaining a healthy lifestyle and regular check-ups.
                """)

        # Gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability[1] * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Heart Disease Risk Level"},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkred" if prediction == 1 else "green"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 50
                }
            }
        ))

        st.plotly_chart(fig, use_container_width=True)

        # Risk factors
        st.markdown('<p class="sub-header">🎯 Key Risk Factors Identified</p>', unsafe_allow_html=True)

        risk_factors = []
        if age > 55:
            risk_factors.append(f"Age ({age} years) - Higher risk after 55")
        if resting_bp > 140:
            risk_factors.append(f"High Blood Pressure ({resting_bp} mm Hg)")
        if cholesterol > 240:
            risk_factors.append(f"High Cholesterol ({cholesterol} mg/dl)")
        if fasting_bs_val == 1:
            risk_factors.append("Elevated Fasting Blood Sugar")
        if max_hr < 120:
            risk_factors.append(f"Low Maximum Heart Rate ({max_hr} bpm)")
        if exercise_angina_val == 1:
            risk_factors.append("Exercise Induced Angina")

        if risk_factors:
            for factor in risk_factors:
                st.warning(f"⚠️ {factor}")
        else:
            st.success("✅ No major risk factors identified")


def show_model_evaluation(results, df):
    st.markdown('<p class="sub-header">🎯 Model Evaluation & Performance</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Test Accuracy", f"{results['test_accuracy'] * 100:.2f}%")
        st.metric("Training Accuracy", f"{results['train_accuracy'] * 100:.2f}%")

    with col2:
        st.metric("Cross-Val Score", f"{results['cv_mean'] * 100:.2f}%")
        st.metric("CV Std Dev", f"±{results['cv_std'] * 100:.2f}%")

    with col3:
        st.metric("ROC-AUC Score", f"{results['roc_auc']:.3f}")
        gap = results['overfitting_gap'] * 100
        st.metric("Overfitting Gap", f"{gap:.2f}%")

    # Interpretation
    st.markdown("### 📊 What These Metrics Mean")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Accuracy Metrics:**
        - **Test Accuracy**: Performance on unseen data (most important)
        - **Training Accuracy**: Performance on training data
        - **Overfitting Gap**: Difference between train and test
          - < 5%: Excellent ✅
          - 5-10%: Good ⚠️
          - > 10%: Overfitting ❌
        """)

    with col2:
        st.markdown("""
        **Validation Metrics:**
        - **Cross-Validation**: Average of 5-fold CV (more reliable)
        - **ROC-AUC**: Ability to distinguish classes
          - 0.5: Random guessing
          - 0.7-0.8: Good
          - 0.8-0.9: Excellent
          - > 0.9: Outstanding
        """)

    # ROC Curve
    st.markdown("### ROC Curve")

    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(results['y_test'], results['y_pred_proba'][:, 1])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fpr, y=tpr,
        mode='lines',
        name=f'ROC Curve (AUC = {results["roc_auc"]:.3f})',
        line=dict(color='red', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='gray', width=1, dash='dash')
    ))
    fig.update_layout(
        title='Receiver Operating Characteristic (ROC) Curve',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        yaxis=dict(scaleanchor="x", scaleratio=1),
        xaxis=dict(constrain='domain'),
        width=700, height=500
    )
    st.plotly_chart(fig, use_container_width=True)

    # Confusion Matrix
    st.markdown("### Confusion Matrix")
    cm = confusion_matrix(results['y_test'], results['y_pred'])

    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=['Predicted Healthy', 'Predicted Disease'],
        y=['Actual Healthy', 'Actual Disease'],
        colorscale='RdYlGn_r',
        text=cm,
        texttemplate='%{text}',
        textfont={"size": 20}
    ))
    fig.update_layout(title='Confusion Matrix', width=500, height=500)
    st.plotly_chart(fig, use_container_width=True)

    # Classification Report
    st.markdown("### Detailed Classification Report")
    report = classification_report(results['y_test'], results['y_pred'], output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)


def show_analytics(df, results, data_source):
    st.markdown('<p class="sub-header">📈 Data Analytics & Insights</p>', unsafe_allow_html=True)

    st.info(f"📊 Analyzing {data_source} with {len(df):,} patient records")

    tab1, tab2, tab3 = st.tabs(["Overview", "Feature Analysis", "Correlations"])

    with tab1:
        st.markdown("### Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Samples", f"{len(df):,}")
        with col2:
            st.metric("Heart Disease Cases", f"{df['target'].sum():,}")
        with col3:
            st.metric("Healthy Cases", f"{(df['target'] == 0).sum():,}")
        with col4:
            st.metric("Disease Prevalence", f"{(df['target'].sum() / len(df) * 100):.1f}%")

        # Age distribution
        fig1 = px.histogram(df, x='age', color='target',
                            title='Age Distribution by Heart Disease Status',
                            labels={'target': 'Heart Disease', 'age': 'Age (years)'},
                            color_discrete_map={0: 'green', 1: 'red'})
        st.plotly_chart(fig1, use_container_width=True)

        # Gender distribution
        gender_dist = df.groupby(['sex', 'target']).size().reset_index(name='count')
        gender_dist['sex'] = gender_dist['sex'].map({0: 'Female', 1: 'Male'})
        gender_dist['target'] = gender_dist['target'].map({0: 'Healthy', 1: 'Heart Disease'})

        fig2 = px.bar(gender_dist, x='sex', y='count', color='target',
                      title='Gender Distribution by Heart Disease Status',
                      labels={'sex': 'Gender', 'count': 'Number of Cases'},
                      color_discrete_map={'Healthy': 'green', 'Heart Disease': 'red'},
                      barmode='group')
        st.plotly_chart(fig2, use_container_width=True)

    with tab2:
        st.markdown("### Feature Importance Analysis")

        feature_names = ['Age', 'Sex', 'Chest Pain Type', 'Resting BP', 'Cholesterol',
                         'Fasting Blood Sugar', 'Resting ECG', 'Max Heart Rate',
                         'Exercise Angina', 'Oldpeak', 'Slope', 'CA', 'Thal']

        importances = results['model'].feature_importances_
        feature_imp = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importances
        }).sort_values('Importance', ascending=False)

        fig3 = px.bar(feature_imp, x='Importance', y='Feature', orientation='h',
                      title='Feature Importance for Heart Disease Prediction',
                      color='Importance',
                      color_continuous_scale='Reds')
        st.plotly_chart(fig3, use_container_width=True)

        # Box plots
        st.markdown("### Distribution of Key Features")

        col1, col2 = st.columns(2)

        with col1:
            fig4 = px.box(df, x='target', y='age', color='target',
                          title='Age Distribution',
                          labels={'target': 'Heart Disease', 'age': 'Age (years)'},
                          color_discrete_map={0: 'green', 1: 'red'})
            st.plotly_chart(fig4, use_container_width=True)

            fig6 = px.box(df, x='target', y='resting_bp', color='target',
                          title='Resting Blood Pressure Distribution',
                          labels={'target': 'Heart Disease', 'resting_bp': 'BP (mm Hg)'},
                          color_discrete_map={0: 'green', 1: 'red'})
            st.plotly_chart(fig6, use_container_width=True)

        with col2:
            fig5 = px.box(df, x='target', y='cholesterol', color='target',
                          title='Cholesterol Distribution',
                          labels={'target': 'Heart Disease', 'cholesterol': 'Cholesterol (mg/dl)'},
                          color_discrete_map={0: 'green', 1: 'red'})
            st.plotly_chart(fig5, use_container_width=True)

            fig7 = px.box(df, x='target', y='max_heart_rate', color='target',
                          title='Maximum Heart Rate Distribution',
                          labels={'target': 'Heart Disease', 'max_heart_rate': 'Max HR (bpm)'},
                          color_discrete_map={0: 'green', 1: 'red'})
            st.plotly_chart(fig7, use_container_width=True)

    with tab3:
        st.markdown("### Feature Correlations")

        corr_matrix = df.drop('target', axis=1).corr()

        feature_names = ['Age', 'Sex', 'CP', 'BP', 'Chol', 'FBS', 'ECG', 'HR', 'Angina', 'Oldpeak', 'Slope', 'CA',
                         'Thal']

        fig10 = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=feature_names,
            y=feature_names,
            colorscale='RdBu',
            zmid=0
        ))
        fig10.update_layout(title='Feature Correlation Heatmap', height=600)
        st.plotly_chart(fig10, use_container_width=True)


def show_about_page():
    st.markdown('<p class="sub-header">ℹ️ About This System</p>', unsafe_allow_html=True)

    st.markdown("""
    ### Heart Disease Detective System

    Educational tool demonstrating machine learning for heart disease risk prediction.

    #### 📥 Using Real Kaggle Data

    1. Download from [Kaggle Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset)
    2. Save as `heart.csv` in the same folder as this app
    3. Restart the app

    #### 🤖 Model Information

    - **Algorithm**: Regularized Random Forest
    - **Overfitting Prevention**: 
      - Shallow trees (max_depth=4)
      - Minimum samples per leaf (7)
      - Feature subsampling
      - Balanced class weights
    - **Validation**: 5-fold cross-validation
    - **Metrics**: Accuracy, ROC-AUC, Precision, Recall

    #### 📊 Expected Performance

    With real data, expect:
    - **Test Accuracy**: 75-85% (realistic for medical ML)
    - **ROC-AUC**: 0.80-0.90
    - **Overfitting Gap**: < 5%

    **98% accuracy suggests overfitting!** This improved version uses regularization to prevent that.

    #### ⚠️ Medical Disclaimer

    For educational purposes only. Not for medical diagnosis.
    Always consult healthcare professionals.

    ---

    **Developed with ❤️ for educational purposes**
    """)


if __name__ == "__main__":
    main()