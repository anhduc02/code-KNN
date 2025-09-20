# Phân loại chữ số viết tay dùng KNN
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# 1. Tải dữ liệu digits (1797 ảnh, 8x8 pixel)
digits = load_digits()
X, y = digits.data, digits.target

print("Kích thước dữ liệu X:", X.shape)
print("Kích thước nhãn y:", y.shape)

# 2. Chia dữ liệu thành train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# 3. Tạo và huấn luyện mô hình KNN (k=5)
k = 5
model = KNeighborsClassifier(n_neighbors=k)
model.fit(X_train, y_train)

# 4. Dự đoán trên tập test
y_pred = model.predict(X_test)

# 5. Đánh giá độ chính xác
acc = accuracy_score(y_test, y_pred)
print("Độ chính xác KNN với k=5:", round(acc, 3))

# 6. Vẽ ma trận nhầm lẫn
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Nhãn dự đoán")
plt.ylabel("Nhãn thực tế")
plt.title(f"Confusion Matrix (Accuracy={acc:.3f})")
plt.show()

# 7. Thử thay đổi k để xem độ chính xác
acc_list = []
for k in range(1, 11):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    pred = knn.predict(X_test)
    acc_list.append(accuracy_score(y_test, pred))

plt.plot(range(1, 11), acc_list, marker="o")
plt.xlabel("Số hàng xóm k")
plt.ylabel("Accuracy")
plt.title("Độ chính xác thay đổi theo k")
plt.show()

# 8. Hiển thị một số ảnh gốc + nhãn thật
plt.figure(figsize=(10, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(digits.images[i], cmap="gray")
    plt.title(f"Nhãn: {digits.target[i]}")
    plt.axis("off")
plt.suptitle("Một vài ảnh trong tập dữ liệu", fontsize=14)
plt.show()

# 9. Hiển thị ảnh test + dự đoán
plt.figure(figsize=(10, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_test[i].reshape(8, 8), cmap="gray")
    plt.title(f"Thật: {y_test[i]}\nĐoán: {y_pred[i]}")
    plt.axis("off")
plt.suptitle("Một số dự đoán KNN", fontsize=14)
plt.show()
