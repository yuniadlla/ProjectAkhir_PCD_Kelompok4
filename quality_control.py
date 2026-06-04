import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score


DATASET_PATH = "QC_Dataset"
CLASSES = ["normal", "defect"]


def load_images():
    images = []
    labels = []
    paths = []

    for label in CLASSES:
        folder = os.path.join(DATASET_PATH, label)

        for file in os.listdir(folder):
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                path = os.path.join(folder, file)
                img = cv2.imread(path)

                if img is not None:
                    images.append(img)
                    labels.append(label)
                    paths.append(path)

    return images, labels, paths


def extract_features(img):
    img = cv2.resize(img, (512, 512))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blur, 50, 150)

    # Threshold untuk area gelap seperti coretan, lubang, robek, lipatan
    _, thresh_dark = cv2.threshold(
        blur,
        90,
        255,
        cv2.THRESH_BINARY_INV
    )

    # Morphology
    kernel = np.ones((3, 3), np.uint8)
    thresh_dark = cv2.morphologyEx(thresh_dark, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        thresh_dark,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contour_areas = [
        cv2.contourArea(c)
        for c in contours
        if cv2.contourArea(c) > 50
    ]

    total_dark_area = np.sum(contour_areas) if len(contour_areas) > 0 else 0
    max_dark_area = np.max(contour_areas) if len(contour_areas) > 0 else 0
    contour_count = len(contour_areas)

    edge_density = np.sum(edges > 0) / edges.size
    dark_ratio = np.sum(thresh_dark > 0) / thresh_dark.size
    gray_std = np.std(gray)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    features = [
        total_dark_area,
        max_dark_area,
        contour_count,
        edge_density,
        dark_ratio,
        gray_std,
        lap_var
    ]

    return np.array(features), thresh_dark, edges


def draw_defect_boxes(img):
    display = img.copy()
    img_resized = cv2.resize(display, (512, 512))

    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, thresh = cv2.threshold(
        blur,
        90,
        255,
        cv2.THRESH_BINARY_INV
    )

    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for c in contours:
        area = cv2.contourArea(c)

        if area > 300:
            x, y, w, h = cv2.boundingRect(c)

            cv2.rectangle(
                img_resized,
                (x, y),
                (x + w, y + h),
                (0, 0, 255),
                2
            )

    return img_resized, thresh


# ================================
# LOAD DATASET
# ================================

images, labels, paths = load_images()

if len(images) == 0:
    print("Dataset tidak ditemukan atau kosong.")
    exit()

print("Jumlah gambar:", len(images))
print("Label:", labels)


# ================================
# EKSTRAKSI FITUR
# ================================

X = []
y = []

for img, label in zip(images, labels):
    features, _, _ = extract_features(img)
    X.append(features)
    y.append(label)

X = np.array(X)
y = np.array(y)


# ================================
# TRAIN KNN
# ================================

model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=1)
)

model.fit(X, y)

predictions = model.predict(X)


# ================================
# OUTPUT HASIL
# ================================

print("\nHASIL QUALITY CONTROL")
print("=" * 80)
print(f"{'File':<20} {'Label Asli':<12} {'Prediksi':<12} {'Status':<10}")
print("-" * 80)

for path, true_label, pred_label in zip(paths, y, predictions):
    status = "BENAR" if true_label == pred_label else "SALAH"

    print(
        f"{os.path.basename(path):<20} "
        f"{true_label:<12} "
        f"{pred_label:<12} "
        f"{status:<10}"
    )

print("=" * 80)

accuracy = accuracy_score(y, predictions)

print(f"\nAkurasi Sistem: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y, predictions))


# ================================
# CONFUSION MATRIX
# ================================

cm = confusion_matrix(y, predictions, labels=CLASSES)

plt.figure(figsize=(6, 5))
plt.imshow(cm)
plt.title("Confusion Matrix Quality Control")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(range(len(CLASSES)), CLASSES)
plt.yticks(range(len(CLASSES)), CLASSES)

for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=14)

plt.colorbar()
plt.tight_layout()
plt.show()


# ================================
# VISUALISASI HASIL
# ================================

for img, path, pred_label in zip(images, paths, predictions):
    result_img, thresh = draw_defect_boxes(img)

    original = cv2.resize(img, (512, 512))

    plt.figure(figsize=(14, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(thresh, cmap="gray")
    plt.title("Threshold / Area Gelap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB))
    plt.title(f"Prediksi: {pred_label.upper()}")
    plt.axis("off")

    plt.suptitle(os.path.basename(path))
    plt.tight_layout()
    plt.show()


# ================================
# RINGKASAN AKHIR
# ================================

print("\nPROGRAM SELESAI")
print("=" * 50)
print("Sistem menggunakan:")
print("1. Grayscale")
print("2. Gaussian Blur")
print("3. Thresholding")
print("4. Contour Detection")
print("5. Ekstraksi fitur citra")
print("6. KNN untuk klasifikasi normal dan defect")