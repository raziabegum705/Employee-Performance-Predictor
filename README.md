# 🏆 Employee Performance Predictor using Data Analytics

> **AI-powered HR analytics dashboard** — predict, analyse & optimise workforce performance using Machine Learning + Streamlit.

---

## 📌 Problem Statement

Companies struggle to identify high-performing employees early and intervene before low performers leave or drag productivity down. This project builds a **data-driven system** that predicts employee performance levels (High / Average / Low) using historical HR data and Machine Learning.

---

## 💼 Business Value

| Stakeholder | How this helps |
|---|---|
| HR Manager | Early identification of at-risk employees |
| Team Lead | Prioritise training investment wisely |
| Business Analyst | Correlate engagement & absenteeism to output |
| Recruiter | Understand which profiles historically perform best |

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Language | Python 3.10+ |
| Dashboard | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (Random Forest) |
| Visualisation | Matplotlib, Seaborn |
| Dataset | Synthetic HR data (600 rows, 17 columns) |

---

## 📁 Project Structure

```
Employee-Performance-Predictor/
│
├── app.py                  ← Main Streamlit dashboard (all-in-one)
├── data/
│   └── employee_data.csv   ← Synthetic HR dataset (609 rows)
├── requirements.txt        ← Python dependencies
└── README.md               ← This file
```

---


```

Then open **http://localhost:8501** in your browser.

---

## 📊 Dataset Columns

| Column | Description |
|---|---|
| Employee_ID | Unique identifier |
| Age, Gender, Education | Demographics |
| Department, Job_Level, Region | Organizational info |
| Experience_Yrs, Salary | Career metrics |
| Training_Hours | Learning investment |
| Projects_Done | Output quantity |
| Absent_Days | Attendance |
| KPI_Score | Performance metric (40–100) |
| Engagement | Employee satisfaction (1–5) |
| Overtime_Hrs | Extra effort hours |
| **Performance** | **Target: Low / Average / High** |

---

## 🤖 ML Model

- **Algorithm**: Random Forest Classifier (200 trees)
- **Train/Test Split**: 80 / 20
- **Evaluation**: Accuracy, Weighted F1, 5-Fold Cross-Validation
- **Key Features**: KPI Score, Engagement, Training Hours, Absent Days, Projects Done

---

## 🎯 Dashboard Features

- ✅ Sidebar filters (Department, Gender, Job Level, Salary range)
- ✅ 8 interactive EDA charts (bar, stacked, histogram, boxplot, scatter, heatmap, pie)
- ✅ Model metrics + Confusion Matrix + Feature Importance
- ✅ **Live Prediction Form** — enter employee details → get instant AI prediction
- ✅ Auto-generated HR insights
- ✅ Raw data table toggle

---

## 📸 Results

- Model Accuracy: ~85%+
- F1 Score: ~84%+
- CV Score: ~84%+

---


