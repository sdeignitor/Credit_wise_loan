

#%%
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


# %%
df = pd.read_csv("loan_approval_data.csv")


# %%
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.describe())


# %%
## HANDLE MISSING VALUES

categorical_cols = df.select_dtypes(include=["object"]).columns
numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns


# %%
from sklearn.impute import SimpleImputer

num_imp = SimpleImputer(strategy="mean")
df[numerical_cols] = num_imp.fit_transform(df[numerical_cols])

cat_imp = SimpleImputer(strategy="most_frequent")
df[categorical_cols] = cat_imp.fit_transform(df[categorical_cols])

df.head()
df.isnull().sum()


# %%
## E D ANALYSIS
import matplotlib.pyplot as plt

class_counts = df["Loan_Approved"].value_counts()
plt.pie(class_counts, labels= ["no", "yes"], autopct='%1.1f%%') 
plt.title("is loan approved or not")
plt.show()


# %%
## ANALYSE CATEGORIES

gender_cnts= df["Gender"].value_counts()
ax= sns.barplot(gender_cnts)
ax.bar_label(ax.containers[0])

edu_cnts= df["Education_Level"].value_counts()
ax= sns.barplot(edu_cnts)
ax.bar_label(ax.containers[0])


# %%
## ANALYSE INCOME

sns.histplot(
    data = df,
    x = "Applicant_Income",
    bins = 20
    )


# %%
## COAPPLICANT INCOME
sns.histplot(
    data = df,
    x = "Coapplicant_Income",
    bins = 20
    )


# %%
## outliers boxplot

sns.boxplot(
    data = df,
    y = "Applicant_Income",
    x = "Loan_Approved"
    )


# %%
fig, axes= plt.subplots(2,2)
sns.boxplot(ax=axes[0,0], data = df, x = "Loan_Approved", y = "Applicant_Income")
sns.boxplot(ax=axes[0,1], data = df, x = "Loan_Approved", y = "Credit_Score")
sns.boxplot(ax=axes[1,0], data = df, x = "Loan_Approved", y = "DTI_Ratio")
sns.boxplot(ax=axes[1,1], data = df, x = "Loan_Approved", y = "Savings")


# %%
## CREDIT SCORE WISE LOAN APPROVAL
sns.histplot(
    data = df,
    x = "Credit_Score",
    bins = 20,
    hue = "Loan_Approved",
    multiple = "stack"
)


# %%
## REMOVE APPLICANT ID
df.drop("Applicant_ID", axis = 1, inplace = True)

df.head()
df.columns
df.info()


# %%
## ENCODE CATEGORICAL VARIABLES 

from sklearn.preprocessing import LabelEncoder, OneHotEncoder 

le = LabelEncoder()
df["Education_Level"] = le.fit_transform(df["Education_Level"])
df["Loan_Approved"] = le.fit_transform(df["Loan_Approved"])

df.head()


# %%
cols = ["Employment_Status", "Marital_Status","Loan_Purpose", "Property_Area", "Gender", "Employer_Category"]
ohe = OneHotEncoder(drop = "first", sparse_output = False, handle_unknown = "ignore")
encoded = ohe.fit_transform(df[cols])
encoded_df = pd.DataFrame(encoded, columns = ohe.get_feature_names_out(cols), index=df.index)

df = pd.concat([df.drop(columns=cols, axis=1), encoded_df], axis = 1)


# %%
# df.head()
# df.describe()
df.info()   


# %%
## CORRELATION HEATMAP (detect multicollinearity, feature selection)
num_cols = df.select_dtypes(include="number")
num_cols.corr()["Loan_Approved"].sort_values(ascending=False)

plt.figure(figsize=(12,8))
sns.heatmap(
    corr_matrix,
    annot=True, 
    fmt=".2f",
    cmap="coolwarm"
    )


# %%
## train test split , feature scaling

X = df.drop("Loan_Approved", axis=1)
y = df["Loan_Approved"]
y.head()


# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_test.head()


# %%
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_test_scaled


# %%
## TRAIN AND EVALUATE MODELS

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix, accuracy_score

log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)

y_pred = log_model.predict(X_test_scaled)
print("Logistic Regression")
print("Precision:", precision_score(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


# %%
## KNN MODEL
from sklearn.neighbors import KNeighborsClassifier

knn_model = KNeighborsClassifier(n_neighbors=9)
knn_model.fit(X_train_scaled, y_train)

y_pred = knn_model.predict(X_test_scaled)
print("KNN MODEL")
print("Precision:", precision_score(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


# %%
## NAIVE BAYES MODEL
from sklearn.naive_bayes import GaussianNB

nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)

y_pred = nb_model.predict(X_test_scaled)
print("NAIVE BAYES MODEL")
print("Precision:", precision_score(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


# %%
## FEATURE ENGINEERING - ADD OR TRANSFORM FEATURES
df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
df["Credit_Score_sq"] = df["Credit_Score"] ** 2

X = df.drop(["Loan_Approved", "Credit_Score", "DTI_Ratio"], axis=1)
y = df["Loan_Approved"]

## train test split 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train.head()


# %%
## again logistic regression model after feature engineering

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix, accuracy_score

log_model = LogisticRegression()
log_model.fit(X_train_scaled, y_train)

y_pred = log_model.predict(X_test_scaled)
print("Logistic Regression")
print("Precision:", precision_score(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


