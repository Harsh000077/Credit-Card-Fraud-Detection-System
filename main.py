import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE

# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv("data/creditcard.csv")

# =========================
# 2. BALANCED MINI DATASET (FAST VERSION)
# =========================
fraud = df[df['Class'] == 1]
normal = df[df['Class'] == 0].sample(n=5000, random_state=42)

df = pd.concat([fraud, normal])

print("Dataset shape after balancing:", df.shape)
print(df['Class'].value_counts())

# =========================
# 3. SPLIT FEATURES & TARGET
# =========================
X = df.drop('Class', axis=1)
y = df['Class']

# =========================
# 4. FEATURE SCALING
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# 5. TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 6. HANDLE IMBALANCE (SMOTE)
# =========================
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("After SMOTE:", np.bincount(y_train_res))

# =========================
# 7. MODEL TRAINING
# =========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train_res, y_train_res)

# =========================
# 8. PREDICTION
# =========================
y_pred = model.predict(X_test)

# =========================
# 9. EVALUATION
# =========================
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/confusion_matrix.png")
plt.show()

# =========================
# 10. SIMPLE FRAUD PREDICTION TEST
# =========================
sample = X_test[0].reshape(1, -1)
prediction = model.predict(sample)

if prediction[0] == 1:
    print("\n⚠️ FRAUD DETECTED!")
else:
    print("\n✅ NORMAL TRANSACTION")