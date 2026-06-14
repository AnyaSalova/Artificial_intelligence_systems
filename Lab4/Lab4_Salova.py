import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import NearestCentroid
from sklearn.linear_model import Perceptron
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, roc_curve, accuracy_score)
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score, silhouette_score
from sklearn.model_selection import train_test_split, cross_val_score
import warnings
warnings.filterwarnings('ignore')
from sklearn.metrics.pairwise import euclidean_distances

# ================== ЗАГРУЗКА ДАННЫХ ==================
train = pd.read_csv('disease_train.csv')#обучающие данные
test  = pd.read_csv('disease_public_test.csv')#тестовые без меток
sub   = pd.read_csv('disease_sample_submission.csv')#правильные ответы для теста

print("Train shape:", train.shape)
print("Test  shape:", test.shape)
print("\nПервые 5 строк train:")
print(train.head().to_string())
print("\nСтатистика целевой переменной:")
print(train['Y'].value_counts())
print("\nПропуски в train:\n", train.isnull().sum())
print("Пропуски в test:\n",  test.isnull().sum())
print("\nОписательная статистика признаков:")
print(train.describe().to_string())

X_train = train.drop('Y', axis=1)  #всё кроме столбца Y
y_train = train['Y'] #только столбец Y
X_test  = test.copy()
y_test  = sub['Y']

# ================== СЫРЫЕ ДАННЫЕ ==================
print("\n" + "="*60)
print("ОЦЕНКА НА СЫРЫХ ДАННЫХ")
print("="*60)

# --- NearestCentroid ---
nc_raw = NearestCentroid() #Создаём классификатор NearestCentroid и обучаем его
nc_raw.fit(X_train, y_train) #fit это и есть "обучение": модель смотрит на X_train и y_train и вычисляет центроиды классов
y_pred_nc_raw = nc_raw.predict(X_test) #Делаем предсказания на тестовых данных. Модель для каждой строки X_test говорит: "это класс 0" или "это класс 1"
# NearestCentroid не умеет выдавать вероятности, поэтому считаем их вручную через расстояния.
dists = euclidean_distances(X_test, nc_raw.centroids_)  # dists[:, 0] — расстояние до центроида класса 0, dists[:, 1] — до класса 1
y_score_nc_raw = dists[:, 0] / (dists[:, 0] + dists[:, 1])

acc_nc_raw = accuracy_score(y_test, y_pred_nc_raw)
auc_nc_raw = roc_auc_score(y_test, y_score_nc_raw)
print("\n--- NearestCentroid (сырые данные) ---")
print(classification_report(y_test, y_pred_nc_raw))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_nc_raw))
print(f"Accuracy: {acc_nc_raw:.4f}  ROC-AUC: {auc_nc_raw:.4f}")

# --- Perceptron ---
perc_raw = Perceptron(random_state=42, max_iter=1000)
perc_raw.fit(X_train, y_train)
y_pred_perc_raw = perc_raw.predict(X_test)
# Perceptron: decision_function для ROC
y_score_perc_raw = perc_raw.decision_function(X_test)

acc_perc_raw = accuracy_score(y_test, y_pred_perc_raw)
auc_perc_raw = roc_auc_score(y_test, y_score_perc_raw)
print("\n--- Perceptron (сырые данные) ---")
print(classification_report(y_test, y_pred_perc_raw))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_perc_raw))
print(f"Accuracy: {acc_perc_raw:.4f}  ROC-AUC: {auc_perc_raw:.4f}")

# ================== МАСШТАБИРОВАНИЕ ==================
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print("\n" + "="*60)
print("ОЦЕНКА ПОСЛЕ МАСШТАБИРОВАНИЯ (StandardScaler)")
print("="*60)

# --- NearestCentroid scaled ---
nc_sc = NearestCentroid()
nc_sc.fit(X_train_sc, y_train)
y_pred_nc_sc = nc_sc.predict(X_test_sc)
dists_sc = euclidean_distances(X_test_sc, nc_sc.centroids_)
y_score_nc_sc = dists_sc[:, 0] / (dists_sc[:, 0] + dists_sc[:, 1])

acc_nc_sc = accuracy_score(y_test, y_pred_nc_sc)
auc_nc_sc = roc_auc_score(y_test, y_score_nc_sc)
print("\n--- NearestCentroid (масштабированные данные) ---")
print(classification_report(y_test, y_pred_nc_sc))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_nc_sc))
print(f"Accuracy: {acc_nc_sc:.4f}  ROC-AUC: {auc_nc_sc:.4f}")

# --- Perceptron scaled ---
perc_sc = Perceptron(random_state=42, max_iter=1000)
perc_sc.fit(X_train_sc, y_train)
y_pred_perc_sc = perc_sc.predict(X_test_sc)
y_score_perc_sc = perc_sc.decision_function(X_test_sc)

acc_perc_sc = accuracy_score(y_test, y_pred_perc_sc)
auc_perc_sc = roc_auc_score(y_test, y_score_perc_sc)
print("\n--- Perceptron (масштабированные данные) ---")
print(classification_report(y_test, y_pred_perc_sc))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred_perc_sc))
print(f"Accuracy: {acc_perc_sc:.4f}  ROC-AUC: {auc_perc_sc:.4f}")

# ================== СВОДНАЯ ТАБЛИЦА ==================
results = pd.DataFrame({
    'Модель':    ['NearestCentroid raw', 'NearestCentroid scaled',
                  'Perceptron raw',      'Perceptron scaled'],
    'Accuracy':  [acc_nc_raw, acc_nc_sc, acc_perc_raw, acc_perc_sc],
    'ROC-AUC':   [auc_nc_raw, auc_nc_sc, auc_perc_raw, auc_perc_sc],
})
print("\n" + "="*60)
print("СВОДНАЯ ТАБЛИЦА МЕТРИК")
print("="*60)
print(results.to_string(index=False))

# ================== РАЗНЫЕ РАЗБИЕНИЯ ==================
print("\n" + "="*60)
print("ОБУЧЕНИЕ НА МАСШТАБИРОВАННЫХ ДАННЫХ С РАЗНЫМИ РАЗБИЕНИЯМИ")
print("="*60)

all_data = pd.concat([
    train,
    pd.DataFrame(X_test.values, columns=X_train.columns).assign(Y=y_test.values)
], ignore_index=True)
X_all = all_data.drop('Y', axis=1)
y_all = all_data['Y']

results_splits = []
for rs, label in [(42, 'random_state=42'), (123, 'random_state=123')]:
    Xtr, Xte, ytr, yte = train_test_split(X_all, y_all, test_size=0.3, random_state=rs)
    sc = StandardScaler()
    Xtr_s = sc.fit_transform(Xtr)
    Xte_s = sc.transform(Xte)
    for name, clf in [('NearestCentroid', NearestCentroid()),
                      ('Perceptron',      Perceptron(random_state=42, max_iter=1000))]:
        clf.fit(Xtr_s, ytr)
        acc = accuracy_score(yte, clf.predict(Xte_s))
        results_splits.append({'Split': label, 'Модель': name, 'Accuracy': round(acc, 4)})
        print(f"{name} | test_size=0.3 {label}: accuracy = {acc:.4f}")

# Кросс-валидация
for name, clf in [('NearestCentroid', NearestCentroid()),
                  ('Perceptron',      Perceptron(random_state=42, max_iter=1000))]:
    cv = cross_val_score(clf, X_train_sc, y_train, cv=5, scoring='accuracy')
    print(f"{name} | 5-fold CV (train, масштаб.): mean={cv.mean():.4f} ±{cv.std():.4f}")

# ================== КЛАСТЕРИЗАЦИЯ KMeans ==================
print("\n" + "="*60)
print("КЛАСТЕРИЗАЦИЯ (KMeans, n_clusters=2)")
print("="*60)
km = KMeans(n_clusters=2, random_state=42, n_init=10)
km.fit(X_train_sc)
test_clusters = km.predict(X_test_sc)

ari = adjusted_rand_score(y_test, test_clusters)
ami = adjusted_mutual_info_score(y_test, test_clusters)
sil = silhouette_score(X_test_sc, test_clusters)
print(f"Adjusted Rand Index (ARI): {ari:.3f}")
print(f"Adjusted Mutual Info (AMI): {ami:.3f}")
print(f"Silhouette Score:           {sil:.3f}")

# ================== ВИЗУАЛИЗАЦИЯ ==================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
scatter1 = axes[0].scatter(X_test_sc[:, 0], X_test_sc[:, 1], c=test_clusters, cmap='viridis', alpha=0.6)
axes[0].set_xlabel('X1 (scaled)'); axes[0].set_ylabel('X2 (scaled)')
axes[0].set_title('Кластеры KMeans (n=2)')
plt.colorbar(scatter1, ax=axes[0], label='Кластер')
scatter2 = axes[1].scatter(X_test_sc[:, 0], X_test_sc[:, 1], c=y_test, cmap='coolwarm', alpha=0.6)
axes[1].set_xlabel('X1 (scaled)'); axes[1].set_ylabel('X2 (scaled)')
axes[1].set_title('Истинные метки Y')
plt.colorbar(scatter2, ax=axes[1], label='Y (0/1)')
plt.tight_layout()
plt.savefig('fig1_clusters.png', dpi=150, bbox_inches='tight')
plt.close()

# ROC-кривые
plt.figure(figsize=(8, 6))
for label, y_score, color in [
    ('NearestCentroid raw',    y_score_nc_raw,   'blue'),
    ('NearestCentroid scaled', y_score_nc_sc,    'cyan'),
    ('Perceptron raw',         y_score_perc_raw, 'red'),
    ('Perceptron scaled',      y_score_perc_sc,  'orange'),
]:
    fpr, tpr, _ = roc_curve(y_test, y_score)
    auc = roc_auc_score(y_test, y_score)
    plt.plot(fpr, tpr, label=f'{label} (AUC={auc:.2f})', color=color)
plt.plot([0,1],[0,1],'k--', label='Random')
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title('ROC-кривые')
plt.legend(loc='lower right'); plt.grid(True)
plt.tight_layout()
plt.savefig('fig2_roc.png', dpi=150, bbox_inches='tight')
plt.close()

# Матрицы ошибок
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
pairs = [
    (y_pred_nc_raw,   'NearestCentroid (сырые)',        axes[0][0]),
    (y_pred_nc_sc,    'NearestCentroid (масштаб.)',     axes[0][1]),
    (y_pred_perc_raw, 'Perceptron (сырые)',             axes[1][0]),
    (y_pred_perc_sc,  'Perceptron (масштаб.)',          axes[1][1]),
]
for y_pred, title, ax in pairs:
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Здоров(0)','Болен(1)'],
                yticklabels=['Здоров(0)','Болен(1)'])
    ax.set_title(title); ax.set_xlabel('Предсказано'); ax.set_ylabel('Истинно')
plt.tight_layout()
plt.savefig('fig3_cm.png', dpi=150, bbox_inches='tight')
plt.close()

print("\nГрафики сохранены: fig1_clusters.png, fig2_roc.png, fig3_cm.png")
print("Готово!")
