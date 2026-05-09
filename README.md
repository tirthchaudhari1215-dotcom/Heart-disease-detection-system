# ❤️ Heart Disease Detective System

An interactive web application for heart disease risk assessment using machine learning.

## 🚀 Features

- **Risk Assessment**: Input health parameters and get instant heart disease risk prediction
- **Interactive Visualizations**: Beautiful charts and graphs powered by Plotly
- **Data Analytics**: Comprehensive analysis of heart disease patterns
- **Machine Learning**: Random Forest classifier with high accuracy
- **User-Friendly Interface**: Clean, intuitive design with Streamlit

## 📋 Requirements

- Python 3.8 or higher
- pip (Python package installer)

## 🔧 Installation

1. **Clone or download the files**
   - heart_disease_app.py
   - requirements.txt

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## ▶️ Running the Application

1. **Navigate to the project directory**
   ```bash
   cd path/to/project
   ```

2. **Run the Streamlit app**
   ```bash
   streamlit run heart_disease_app.py
   ```

3. **Open your browser**
   - The app will automatically open in your default browser
   - If not, go to: http://localhost:8501

## 📖 How to Use

### Home Page
- View system overview and statistics
- Read heart health tips
- Understand the purpose and capabilities

### Risk Assessment
1. Enter your health parameters in the form:
   - Age, sex, chest pain type
   - Blood pressure, cholesterol levels
   - ECG results, heart rate data
   - Exercise-related metrics
   
2. Click "Analyze Risk" button

3. Review your results:
   - Risk level percentage
   - Visual gauge indicator
   - Identified risk factors
   - Health recommendations

### Data Analytics
- **Overview**: Dataset statistics and distributions
- **Feature Analysis**: Importance rankings and distributions
- **Model Performance**: Accuracy metrics and confusion matrix
- **Correlations**: Feature relationships and patterns

### About
- System information
- Feature descriptions
- Medical disclaimers
- Emergency guidance

## 🎯 Key Features Analyzed

The system evaluates 13 clinical parameters:

1. Age
2. Sex
3. Chest Pain Type
4. Resting Blood Pressure
5. Cholesterol Level
6. Fasting Blood Sugar
7. Resting ECG Results
8. Maximum Heart Rate
9. Exercise Induced Angina
10. ST Depression (Oldpeak)
11. Slope of Peak Exercise ST Segment
12. Number of Major Vessels
13. Thalassemia Status

## 🤖 Technology Stack

- **Python**: Core programming language
- **Streamlit**: Web application framework
- **Scikit-learn**: Machine learning (Random Forest)
- **Plotly**: Interactive visualizations
- **Pandas**: Data manipulation
- **NumPy**: Numerical computing

## ⚠️ Important Disclaimers

**MEDICAL DISCLAIMER**: This tool is for educational and informational purposes only. It should NOT be used for actual medical diagnosis or treatment decisions.

- The model uses synthetic training data for demonstration
- Real medical diagnosis requires comprehensive clinical evaluation
- Always consult qualified healthcare professionals for medical advice
- This tool does not replace professional medical assessment

## 🏥 When to Seek Medical Help

Seek immediate medical attention if experiencing:
- Chest pain or discomfort
- Shortness of breath
- Pain in arms, back, neck, jaw, or stomach
- Cold sweat, nausea, or lightheadedness
- Rapid or irregular heartbeat

**Call emergency services (911) immediately!**

## 🔒 Privacy & Data

- All data processing happens locally in your browser session
- No personal health information is stored or transmitted
- The app uses synthetic data for training demonstrations

## 📊 Sample Use Cases

### Educational
- Learn about heart disease risk factors
- Understand machine learning in healthcare
- Explore data visualization techniques

### Demonstration
- Showcase ML application development
- Present healthcare analytics concepts
- Demonstrate Streamlit capabilities

## 🛠️ Troubleshooting

**App won't start:**
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version: `python --version` (should be 3.8+)
- Try: `pip install --upgrade streamlit`

**Import errors:**
- Reinstall requirements: `pip install -r requirements.txt --force-reinstall`

**Port already in use:**
- Run on different port: `streamlit run heart_disease_app.py --server.port 8502`

## 📝 License

This project is for educational purposes. Feel free to modify and use for learning.

## 🤝 Contributing

This is an educational project. Suggestions and improvements are welcome!

## 📧 Support

For issues or questions about the code, please refer to:
- Streamlit documentation: https://docs.streamlit.io
- Scikit-learn documentation: https://scikit-learn.org
- Plotly documentation: https://plotly.com/python

---

**Built with ❤️ for educational purposes**

Remember: Always prioritize your health and consult medical professionals for health concerns!
