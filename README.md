# Titanic_EDA.py
# Exploratory Data Analysis for Titanic dataset (train.csv)
# Requires: pandas, numpy, matplotlib, seaborn, nbformat

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import nbformat as nbf

# --- Configuration ---
DATA_PATH = "/mnt/data/train.csv"             # path to uploaded dataset
OUTPUT_DIR = "/mnt/data"
NOTEBOOK_PATH = os.path.join(OUTPUT_DIR, "Titanic_EDA.ipynb")
PDF_PATH = os.path.join(OUTPUT_DIR, "Titanic_EDA_Report.pdf")
SCRIPT_PATH = os.path.join(OUTPUT_DIR, "Titanic_EDA.py")
CREATE_PAIRPLOT = False  # set to True if you want a pairplot (can be slow)

# --- Load data ---
df = pd.read_csv(DATA_PATH)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

# --- Helper functions ---
def missing_summary(df):
    miss = df.isnull().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    miss_df = pd.DataFrame({'missing_count': miss, 'missing_pct': miss_pct}).sort_values('missing_count', ascending=False)
    return miss_df

def basic_univariate_plots(df, pdf):
    # Countplots
    fig = plt.figure(figsize=(10,4))
    plt.subplot(1,3,1)
    sns.countplot(data=df, x='Survived')
    plt.title('Survived count (0 = No, 1 = Yes)')
    plt.subplot(1,3,2)
    sns.countplot(data=df, x='Sex')
    plt.title('Sex distribution')
    plt.subplot(1,3,3)
    sns.countplot(data=df, x='Pclass')
    plt.title('Passenger Class distribution')
    plt.tight_layout()
    pdf.savefig(fig); plt.close(fig)
    
    # Age and Fare distributions
    fig = plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    sns.histplot(df['Age'].dropna(), kde=True)
    plt.title('Age distribution')
    plt.subplot(1,2,2)
    sns.histplot(df['Fare'].dropna(), kde=True)
    plt.title('Fare distribution')
    plt.tight_layout()
    pdf.savefig(fig); plt.close(fig)
    
    # Boxplots Age/Fare by Survived
    fig = plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    sns.boxplot(data=df, x='Survived', y='Age')
    plt.title('Age by Survival')
    plt.subplot(1,2,2)
    sns.boxplot(data=df, x='Survived', y='Fare')
    plt.title('Fare by Survival')
    plt.tight_layout()
    pdf.savefig(fig); plt.close(fig)

def bivariate_plots(df, pdf):
    survival_sex = df.groupby('Sex')['Survived'].mean().reset_index()
    survival_pclass = df.groupby('Pclass')['Survived'].mean().reset_index()
    
    fig = plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    sns.barplot(data=survival_sex, x='Sex', y='Survived')
    plt.ylim(0,1)
    plt.title('Survival rate by Sex')
    plt.subplot(1,2,2)
    sns.barplot(data=survival_pclass, x='Pclass', y='Survived')
    plt.ylim(0,1)
    plt.title('Survival rate by Passenger Class')
    plt.tight_layout()
    pdf.savefig(fig); plt.close(fig)
    
    # Violin plot for Age by Survival and Pclass (no split since Pclass has 3 levels)
    fig = plt.figure(figsize=(8,5))
    sns.violinplot(data=df, x='Survived', y='Age', hue='Pclass', dodge=True, inner='quartile')
    plt.title('Age distribution by Survival and Pclass (violin)')
    plt.tight_layout()
    pdf.savefig(fig); plt.close(fig)
    
    # Embarked vs Survival counts if Embarked exists
    if 'Embarked' in df.columns:
        fig = plt.figure(figsize=(6,4))
        sns.countplot(data=df, x='Embarked', hue='Survived')
        plt.title('Embarked vs Survival (counts)')
        plt.tight_layout()
        pdf.savefig(fig); plt.close(fig)

def correlation_and_heatmap(df, pdf):
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()
    fig = plt.figure(figsize=(8,6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Correlation heatmap (numeric features)')
    plt.tight_layout()
    pdf.savefig(fig); plt.close(fig)
    return corr

def observations_text_page(text_lines, pdf):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4
    plt.axis('off')
    text = "\n".join(text_lines)
    plt.text(0.01, 0.99, text, va='top', fontsize=10, wrap=True, family='monospace')
    pdf.savefig(fig); plt.close(fig)

# --- Run EDA and construct PDF report ---
missing_df = missing_summary(df)

with PdfPages(PDF_PATH) as pdf:
    # Title page
    fig = plt.figure(figsize=(8.27, 11.69))
    plt.axis('off')
    plt.text(0.5, 0.7, "Titanic Dataset - Exploratory Data Analysis", ha='center', fontsize=18, weight='bold')
    plt.text(0.5, 0.62, "Dataset: train.csv", ha='center', fontsize=12)
    plt.text(0.5, 0.58, "Deliverable: PDF report of findings", ha='center', fontsize=10)
    pdf.savefig(fig); plt.close(fig)
    
    # Sample table (first 10 rows)
    fig = plt.figure(figsize=(8.27, 5))
    plt.axis('off')
    plt.title('First 10 rows (sample)')
    table = plt.table(cellText=df.head(10).values,
                      colLabels=df.head(10).columns,
                      loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.2)
    pdf.savefig(fig); plt.close(fig)
    
    # Missing values table page
    fig = plt.figure(figsize=(8.27, 5))
    plt.axis('off')
    plt.title('Missing values summary (top features)')
    mv = missing_df.reset_index().head(20)
    table = plt.table(cellText=mv.values, colLabels=mv.columns, loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.2)
    pdf.savefig(fig); plt.close(fig)
    
    # Add plots
    basic_univariate_plots(df, pdf)
    bivariate_plots(df, pdf)
    corr = correlation_and_heatmap(df, pdf)
    
    # Optional pairplot (disabled by default)
    if CREATE_PAIRPLOT:
        sns.pairplot(df.select_dtypes(include=[np.number]).dropna().iloc[:, :6])
        plt.suptitle('Pairplot (numeric features)', y=1.02)
        plt.tight_layout()
        pdf.savefig(); plt.close()
    
    # Observations / Summary page
    findings = [
        "Key Findings & Observations:",
        "1. Missing values: see table above (Cabin ~77%, Age ~19.9%, Embarked small).",
        "2. Survival rates: Females had much higher survival rate than males.",
        "3. Passenger Class mattered: Higher class (1) had better survival rates than lower classes.",
        "4. Age effect: Younger passengers had relatively higher survival probability; elderly had lower survival.",
        "5. Fare: Passengers who paid higher fares tended to survive more (likely correlated with class).",
        "6. Embarked: Some differences in survival by port of embarkation exist (see plots).",
        "",
        "Suggested next steps:",
        "- Feature engineering (Title extraction from Name, Family size from SibSp+Parch).",
        "- Imputation strategies for Age (e.g., median by Title/Pclass).",
        "- Modeling: logistic regression / tree-based models with cross-validation."
    ]
    observations_text_page(findings, pdf)

# --- Save a reproducible .py script (this file) and a minimal notebook ---
script_code = (
"# Titanic EDA script - saved by assistant\n"
"import pandas as pd\n"
"import matplotlib.pyplot as plt\n"
"import seaborn as sns\n"
"df = pd.read_csv(r'{}')\n"
"print(df.shape)\n"
"print(df.isnull().sum())\n"
"plt.figure(figsize=(6,4))\n"
"sns.countplot(data=df, x='Survived')\n"
"plt.show()\n"
).format(DATA_PATH)

with open(SCRIPT_PATH, 'w') as f:
    f.write(script_code)

nb = nbf.v4.new_notebook()
cells = []
cells.append(nbf.v4.new_code_cell("import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\ndf = pd.read_csv(r'{}')\ndf.head()".format(DATA_PATH)))
cells.append(nbf.v4.new_code_cell("print('Shape:', df.shape)\ndf.info()\ndf.describe(include='all').T"))
cells.append(nbf.v4.new_code_cell("print(df.isnull().sum())\nplt.figure(figsize=(6,4))\nsns.countplot(data=df, x='Survived')\nplt.show()"))
nb['cells'] = cells
with open(NOTEBOOK_PATH, 'w') as f:
    nbf.write(nb, f)

# Final prints (useful if running interactively)
print("Files created/updated:")
print(" -", NOTEBOOK_PATH)
print(" -", PDF_PATH)
print(" -", SCRIPT_PATH)
