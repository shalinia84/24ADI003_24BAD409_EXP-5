print("A SHALINI-24BAD409")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
df = pd.read_csv(r"C:\Users\SHALINI A\Downloads\archive (15).zip")

print(df.head())
print(df.info())
print(df.describe())

features = ["radius_mean","texture_mean","perimeter_mean","area_mean","smoothness_mean"]
X = df[features]
y = df["diagnosis"]

encoder = LabelEncoder()
y = encoder.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

k_values = range(1,21)
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    accuracies.append(accuracy_score(y_test, pred))

best_k = k_values[np.argmax(accuracies)]
print("\nBest K:", best_k)

knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

comparison = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})
print("\nPrediction Comparison:\n", comparison.head(10))

misclassified = comparison[comparison.Actual != comparison.Predicted]
print("\nMisclassified Cases:\n", misclassified.head())

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Benign","Malignant"],
            yticklabels=["Benign","Malignant"])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - KNN Classifier")
plt.show()

plt.figure(figsize=(7,5))
plt.plot(k_values, accuracies, marker="o", label="Accuracy")
plt.xlabel("Value of K")
plt.ylabel("Model Accuracy")
plt.title("Accuracy vs K Value")
plt.legend()
plt.grid()
plt.show()

X2 = X_scaled[:, :2]
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y, test_size=0.2, random_state=42
)

model2 = KNeighborsClassifier(n_neighbors=best_k)
model2.fit(X2_train, y2_train)

h = .02
x_min, x_max = X2[:,0].min()-1, X2[:,0].max()+1
y_min, y_max = X2[:,1].min()-1, X2[:,1].max()+1

xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

Z = model2.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(7,5))
plt.contourf(xx, yy, Z, alpha=0.3)

scatter = plt.scatter(X2[:,0], X2[:,1], c=y, edgecolor="k", cmap="coolwarm")

plt.xlabel("Radius (Scaled)")
plt.ylabel("Texture (Scaled)")
plt.title("Decision Boundary of KNN Classifier")

plt.legend(*scatter.legend_elements(), title="Diagnosis")
plt.show()
