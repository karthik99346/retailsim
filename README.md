# RetailSim — Monte Carlo Demand Risk Platform
**BU7081 | Programming for Business Analytics**

A data analytics platform for small retailers to simulate demand uncertainty and quantify inventory risk using Monte Carlo simulation.

---

## 📁 Project Structure

```
retail_monte_carlo/
├── app.py                  ← Main Streamlit application
├── simulation.py           ← Monte Carlo simulation engine
├── requirements.txt        ← Python dependencies
├── sample_sales_data.csv   ← Sample dataset for testing
└── README.md
```

---

## 🖥 Run Locally

### Step 1 — Install Python
Make sure Python 3.9+ is installed: https://python.org

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run the app
```bash
streamlit run app.py
```
The app opens automatically at `http://localhost:8501`

---

## 🚀 Deploy to Streamlit Community Cloud (Free)

### Step 1 — Push to GitHub
1. Create a free account at github.com
2. Create a new repository (e.g. `retailsim`)
3. Upload all files: `app.py`, `simulation.py`, `requirements.txt`, `sample_sales_data.csv`

### Step 2 — Deploy on Streamlit Cloud
1. Go to **share.streamlit.io**
2. Sign in with your GitHub account
3. Click **"New app"**
4. Select your repository and branch (`main`)
5. Set **Main file path** to `app.py`
6. Click **"Deploy"**

### Step 3 — Get your live link
Within 2–3 minutes your app is live at:
```
https://YOUR-USERNAME-retailsim-app-XXXX.streamlit.app
```
Copy this link and paste it into your portfolio (Part C).

---

## 🎲 How the Simulation Works

1. User inputs average demand (μ) and variability (σ)
2. NumPy generates N random demand values from Normal(μ, σ)
3. For each scenario: profit = revenue − cost − holding cost − stockout penalty
4. Results aggregated to show probability distributions and risk metrics

## 📊 Features
- Manual input mode or CSV upload
- 10,000+ scenario simulation
- Profit distribution histogram + CDF
- Optimal order quantity finder
- Risk probability dashboard
- Downloadable results CSV
