# Titanic Dataset - Exploratory Data Analysis (EDA)

## 📌 Project Overview
This project is part of the **Data Analyst Internship Task 5**.  
The objective is to perform **Exploratory Data Analysis (EDA)** on the Titanic dataset to extract insights using visual and statistical exploration.

## 🎯 Objective
- Understand the dataset (structure, missing values, distributions).  
- Perform univariate, bivariate, and multivariate analysis.  
- Visualize trends, correlations, and patterns.  
- Summarize insights with clear observations.  

## 🛠 Tools & Libraries
- **Python 3**
- **Jupyter Notebook**
- **Pandas** (data manipulation)
- **NumPy** (numerical operations)
- **Matplotlib** (visualization)
- **Seaborn** (advanced visualization)

## 📂 Dataset
The dataset used is the **Titanic dataset (train.csv)**.  
It contains passenger information such as:
- PassengerId  
- Survived (0 = No, 1 = Yes)  
- Pclass (ticket class)  
- Name, Sex, Age  
- SibSp (siblings/spouses aboard)  
- Parch (parents/children aboard)  
- Ticket, Fare, Cabin, Embarked  

## 🔎 Steps Performed
1. **Data Loading & Inspection**  
   - `.head()`, `.info()`, `.describe()`, `.value_counts()`

2. **Missing Value Analysis**  
   - Identified missing values (`Cabin`, `Age`, `Embarked`)  
   - Visualized with tables and heatmaps  

3. **Univariate Analysis**  
   - Distribution of `Age`, `Fare`, `Sex`, `Pclass`, `Survived`  
   - Histograms, Boxplots  

4. **Bivariate Analysis**  
   - Survival vs Sex  
   - Survival vs Passenger Class  
   - Age and Fare distributions by Survival  
   - Embarked vs Survival  

5. **Multivariate Analysis**  
   - Correlation Heatmap  
   - (Optional) Pairplot for numeric features  

6. **Observations & Findings**  
   - Females had much higher survival rate than males.  
   - Higher-class passengers (1st class) had better survival chances.  
   - Younger passengers had higher chances of survival.  
   - Passengers with higher fares survived more often.  
   - Cabin data is mostly missing and not reliable.  

## 📑 Deliverables
- **[Titanic_EDA.ipynb](Titanic_EDA.ipynb)** → Jupyter Notebook with code and outputs  
- **[Titanic_EDA_Report.pdf](Titanic_EDA_Report.pdf)** → PDF report of findings with visuals  
- **[Titanic_EDA.py](Titanic_EDA.py)** → Python script version of the analysis  

## 🚀 How to Run
1. Clone this repository or download the files.  
2. Install required libraries (if not already installed):  
   ```bash
   pip install pandas numpy matplotlib seaborn notebook
   ```  
3. Open Jupyter Notebook:  
   ```bash
   jupyter notebook Titanic_EDA.ipynb
   ```  
4. Run all cells to reproduce the analysis.  

## ✅ Outcome
By completing this EDA, we:  
- Learned to identify **patterns, anomalies, and trends** in real-world data.  
- Practiced data cleaning, visualization, and interpretation.  
- Gained insights into factors affecting survival on the Titanic.  
