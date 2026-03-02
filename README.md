# House Price Prediction

This project predicts house prices using machine learning models. It includes data preprocessing, model training, evaluation, and a Streamlit web application for interactive predictions.

## Project Structure


house-price-prediction/
│
├── data/
│ ├── raw/ # Original datasets
│ └── processed/ # Cleaned/processed datasets
│
├── house_price_prediction.ipynb
│
├── src/ # Python scripts
│ ├── preprocessing.py
│ ├── train.py
│ ├── evaluate.py
│ └── utils.py
│
├── models/ # Saved trained models
│ ├── linear_regression.pkl
│ └── gradient_boosting.pkl
│
├── reports/ # Analysis and figures
│ ├── figures/
│ └── final_report.pdf
│
├── app.py # Streamlit web app
├── requirements.txt
├── README.md
└── .gitignore


## Installation

1. Clone the repository:
```bash
git clone <repository_url>
cd house-price-prediction

Create a virtual environment:

python -m venv venv
venv\Scripts\activate   # Windows
# source venv/bin/activate  # Linux/Mac

Install dependencies:

pip install -r requirements.txt
Usage
Jupyter Notebook
jupyter notebook

Open house_price_prediction.ipynb and run cells step by step.

Streamlit Web App
streamlit run app.py
Features

Data preprocessing

Train Linear Regression & Gradient Boosting models

Hyperparameter tuning using GridSearchCV

Model evaluation & visualization

Ready-to-run Streamlit web application

Author

Tooba Nadeem


---

### **3️⃣ .gitignore**
```gitignore
# Python
__pycache__/
*.py[cod]
*.pyo
*.pyd
*.env
*.venv

# Virtual environment
venv/
env/

# Jupyter
.ipynb_checkpoints

# Models
models/*.pkl

# Logs
*.log

# OS files
.DS_Store
Thumbs.db

# Streamlit
.streamlit/

# Reports
reports/figures/*.png
reports/final_report.pdf