import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# -----------------------------
# Load Dataset
# -----------------------------
# Replace with real dataset link later
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"

data = pd.read_csv(url)

# For demonstration create synthetic features
np.random.seed(42)
data['NO2'] = np.random.normal(40,10,len(data))
data['PM10'] = np.random.normal(30,8,len(data))
data['O3'] = np.random.normal(25,7,len(data))

# Create air quality category
data['AirQuality'] = np.where(data['PM10']>35,"Poor","Good")

# -----------------------------
# Features and Target
# -----------------------------
X = data[['NO2','PM10','O3']]
y = data['AirQuality']

# -----------------------------
# Train / Validation / Test split
# -----------------------------
X_train, X_temp, y_train, y_temp = train_test_split(X,y,test_size=0.3,random_state=42)

X_val, X_test, y_val, y_test = train_test_split(X_temp,y_temp,test_size=0.5,random_state=42)

# -----------------------------
# Train Model
# -----------------------------
model = RandomForestClassifier()

model.fit(X_train,y_train)

# -----------------------------
# Predictions
# -----------------------------
pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
print(classification_report(y_test,pred))

cm = confusion_matrix(y_test,pred)

plt.figure()
sns.heatmap(cm,annot=True,fmt='d')
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")

# -----------------------------
# Histogram Output
# -----------------------------
plt.figure()
data['PM10'].hist()
plt.title("Distribution of PM10")
plt.savefig("pm10_histogram.png")

# -----------------------------
# Save predictions
# -----------------------------
results = X_test.copy()
results['Prediction'] = pred
results.to_csv("predictions.csv",index=False)

print("Experiment finished. Outputs saved.")
