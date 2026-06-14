# ============================================================
# Лабораторная работа №5
# Исследование инструментов регрессии библиотеки Scikit-learn
# Метод: Lasso (регрессия с L1-регуляризацией)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import warnings
warnings.filterwarnings('ignore')

# --- Инструменты разбивки данных ---
from sklearn.model_selection import train_test_split

# --- Инструменты предобработки ---
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer  # применяет разные преобразования к разным столбцам
from sklearn.pipeline import Pipeline          # объединяет предобработку и модель в одну цепочку

# --- Модели регрессии ---
from sklearn.linear_model import Lasso    # линейная регрессия с L1-штрафом (обнуляет лишние признаки)
from sklearn.linear_model import LassoCV  # то же самое, но сам подбирает лучший alpha через кросс-валидацию

# --- Метрики качества регрессии ---
from sklearn.metrics import mean_squared_error   # средний квадрат ошибки
from sklearn.metrics import mean_absolute_error  # средняя абсолютная ошибка
from sklearn.metrics import r2_score             # коэффициент детерминации (насколько хорошо модель)

# --- Кластеризация ---
from sklearn.cluster import KMeans  # разбивает данные на k групп без учителя

# --- Метрики кластеризации ---
from sklearn.metrics import silhouette_score          # насколько компактны кластеры (от -1 до 1)
from sklearn.metrics import adjusted_rand_score       # совпадение кластеров с истинными метками
from sklearn.metrics import adjusted_mutual_info_score

# --- Снижение размерности для визуализации ---
from sklearn.decomposition import PCA  # сжимает много признаков до 2-х для графика


# ============================================================
# ВСПОМОГАТЕЛЬНАЯ ФУНКЦИЯ для вывода метрик
# ============================================================

def print_metrics(y_true, y_pred, label, elapsed):
    """
    Выводит R², RMSE, MAE и время обучения.
    y_true  — истинные значения
    y_pred  — предсказанные моделью значения
    """
    r2   = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    print(f"  {label}:")
    print(f"    R²={r2:.4f}  RMSE={rmse:.6f}  MAE={mae:.6f}  Время={elapsed:.4f} с")


# ============================================================
# ЧАСТЬ 1 — СИНТЕТИЧЕСКИЙ ДАТАСЕТ (train.tsv)
# ============================================================
# Это искусственные данные: 10 000 строк, 100 признаков.
# Целевая переменная — точная линейная комбинация признаков.
# Используется чтобы проверить, как работает Lasso в идеальных условиях.
# ============================================================

print("=" * 60)
print("ЧАСТЬ 1. СИНТЕТИЧЕСКИЙ ДАТАСЕТ")
print("=" * 60)

# --- Загрузка данных ---
# sep='\t' — столбцы разделены табуляцией
# header=None — нет заголовков, столбцы называются 0, 1, 2 ...
train_syn = pd.read_csv('train.tsv', sep='\t', header=None)
print(f"Размер датасета: {train_syn.shape}")  # (строки, столбцы)

# Все столбцы кроме последнего — признаки (X)
# Последний столбец — целевая переменная (y), которую нужно предсказать
X_syn = train_syn.iloc[:, :-1].values
y_syn = train_syn.iloc[:, -1].values

# --- Разбивка на обучающую и валидационную выборки ---
# 80% данных идут на обучение, 20% — на проверку качества
# random_state=42 фиксирует случайность (чтобы результат был воспроизводимым)
X_train, X_val, y_train, y_val = train_test_split(
    X_syn, y_syn,
    test_size=0.2,
    random_state=42
)


# --- ЭКСПЕРИМЕНТ 1: Lasso на СЫРЫХ данных (без масштабирования) ---
# alpha=0.001 — сила штрафа (чем больше, тем больше коэффициентов обнуляется)
# Ожидаем плохой результат, потому что признаки в разных масштабах
start = time.perf_counter()
model_raw = Lasso(alpha=0.001)
model_raw.fit(X_train, y_train)       # обучение: модель ищет коэффициенты w₁, w₂ ...
y_pred_raw = model_raw.predict(X_val) # предсказание на валидационных данных
elapsed_raw = time.perf_counter() - start

print("\nСырые данные (без масштабирования):")
print_metrics(y_val, y_pred_raw, "Lasso", elapsed_raw)


# --- ЭКСПЕРИМЕНТ 2: Lasso на МАСШТАБИРОВАННЫХ данных ---
# StandardScaler приводит каждый признак к среднему=0 и дисперсии=1
# ВАЖНО: fit_transform применяется только к обучающей выборке!
# К валидационной — только transform (используем параметры из обучающей)
# Иначе модель "подглядит" информацию о валидационных данных

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # вычисляем mean/std и масштабируем
X_val_scaled   = scaler.transform(X_val)        # масштабируем по тем же mean/std

start = time.perf_counter()
model_scaled = Lasso(alpha=0.001)
model_scaled.fit(X_train_scaled, y_train)
y_pred_scaled = model_scaled.predict(X_val_scaled)
elapsed_scaled = time.perf_counter() - start

print("\nМасштабированные данные (StandardScaler):")
print_metrics(y_val, y_pred_scaled, "Lasso", elapsed_scaled)
print("\n>>> Вывод: без масштабирования R²≈0 (модель не работает),")
print("    после масштабирования R²=1.0 (идеально) — потому что")
print("    данные линейно зависимы и Lasso восстанавливает точную формулу.")


# --- Кластеризация KMeans на синтетическом датасете ---
# Разбиваем данные на 2 кластера без знания целевой переменной
# Потом сравниваем: совпали ли кластеры с делением на "высокие/низкие" значения?

kmeans_syn = KMeans(n_clusters=2, random_state=42)
clusters_syn = kmeans_syn.fit_predict(X_val_scaled)

# Делим y на 2 части по медиане (0 = ниже медианы, 1 = выше)
y_bin_syn = (y_val > np.median(y_val)).astype(int)

sil_syn = silhouette_score(X_val_scaled, clusters_syn)
ari_syn = adjusted_rand_score(y_bin_syn, clusters_syn)
ami_syn = adjusted_mutual_info_score(y_bin_syn, clusters_syn)

print(f"\nKMeans кластеризация (k=2):")
print(f"  Silhouette={sil_syn:.4f}  ARI={ari_syn:.4f}  AMI={ami_syn:.4f}")
print(f"  ARI≈0.95 — кластеры почти идеально совпали с делением по медиане")


# ============================================================
# ЧАСТЬ 2 — РЕАЛЬНЫЙ ДАТАСЕТ (ml_moscow_flats.csv)
# ============================================================
# 63 943 квартиры в Москве.
# Признаки: материал стен, этаж, этажность, площадь, площадь кухни, координаты.
# Цель: предсказать цену квартиры в рублях.
# ============================================================

print("\n" + "=" * 60)
print("ЧАСТЬ 2. РЕАЛЬНЫЙ ДАТАСЕТ — КВАРТИРЫ МОСКВЫ")
print("=" * 60)

# --- Загрузка данных ---
# encoding='windows-1251' нужен для корректного чтения кириллицы
df = pd.read_csv('ml_moscow_flats.csv', encoding='windows-1251')
print(f"Размер датасета: {df.shape}")
print(f"Пропуски: {df.isnull().sum().sum()}")

# Удаляем строки с пропусками (их всего 2)
if df.isnull().sum().sum() > 0:
    df = df.dropna()
    print("Пропуски удалены.")

print("\nПервые 3 строки:")
print(df.head(3).to_string())

# --- Определяем признаки и целевую переменную ---
TARGET = 'price'
X = df.drop(TARGET, axis=1)  # все столбцы кроме цены — признаки
y = df[TARGET]               # цена — то, что предсказываем

# Разделяем признаки на числовые и категориальные
# Числовые: можно масштабировать напрямую
# Категориальные: нужно преобразовать в числа (OneHotEncoder)
num_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_features = X.select_dtypes(include=['object']).columns.tolist()

print(f"\nЧисловые признаки: {num_features}")
print(f"Категориальные признаки: {cat_features}")

# --- Разбивка 80/20 ---
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# --- ЭКСПЕРИМЕНТ 1: Lasso на СЫРЫХ данных ---
# passthrough = числовые признаки передаём как есть, без масштабирования
# OneHotEncoder превращает 'brick' → [1, 0], 'monolithBrick' → [0, 1]
# drop='first' убирает один столбец чтобы избежать мультиколлинеарности

preprocessor_raw = ColumnTransformer(transformers=[
    ('числовые', 'passthrough', num_features),
    ('категориальные', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_features)
])

# Pipeline объединяет предобработку и модель:
# данные → preprocessor → LassoCV → предсказание
# LassoCV сам подбирает лучший alpha через кросс-валидацию (5 фолдов)
start = time.perf_counter()
pipeline_raw = Pipeline([
    ('предобработка', preprocessor_raw),
    ('модель', LassoCV(cv=5, max_iter=5000))
])
pipeline_raw.fit(X_train, y_train)
y_pred_real_raw = pipeline_raw.predict(X_val)
elapsed_real_raw = time.perf_counter() - start

alpha_raw = pipeline_raw.named_steps['модель'].alpha_
print(f"\nСырые данные — LassoCV подобрал alpha={alpha_raw:.0f}")
print_metrics(y_val, y_pred_real_raw, "Lasso", elapsed_real_raw)


# --- ЭКСПЕРИМЕНТ 2: Lasso на МАСШТАБИРОВАННЫХ данных ---
# Теперь числовые признаки проходят через StandardScaler

preprocessor_scaled = ColumnTransformer(transformers=[
    ('числовые', StandardScaler(), num_features),
    ('категориальные', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_features)
])

start = time.perf_counter()
pipeline_scaled = Pipeline([
    ('предобработка', preprocessor_scaled),
    ('модель', LassoCV(cv=5, max_iter=5000))
])
pipeline_scaled.fit(X_train, y_train)
y_pred_real_scaled = pipeline_scaled.predict(X_val)
elapsed_real_scaled = time.perf_counter() - start

alpha_scaled = pipeline_scaled.named_steps['модель'].alpha_
print(f"\nМасштабированные данные — LassoCV подобрал alpha={alpha_scaled:.0f}")
print_metrics(y_val, y_pred_real_scaled, "Lasso", elapsed_real_scaled)

print("\n>>> Вывод: R² вырос с 0.5616 до 0.5664 — масштабирование помогло.")
print("    Улучшение небольшое, потому что Lasso линейная модель,")
print("    а зависимость цены квартиры от признаков нелинейна.")


# --- Кластеризация KMeans на реальном датасете ---
# Применяем масштабирование ко всем данным для кластеризации
preprocessor_cluster = ColumnTransformer(transformers=[
    ('числовые', StandardScaler(), num_features),
    ('категориальные', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_features)
])
X_all_scaled = preprocessor_cluster.fit_transform(X)

kmeans_real = KMeans(n_clusters=2, random_state=42)
clusters_real = kmeans_real.fit_predict(X_all_scaled)

# Сравниваем кластеры с делением квартир на дешёвые/дорогие по медиане цены
y_bin_real = (y > np.median(y)).astype(int)

sil_real = silhouette_score(X_all_scaled, clusters_real)
ari_real = adjusted_rand_score(y_bin_real, clusters_real)
ami_real = adjusted_mutual_info_score(y_bin_real, clusters_real)

print(f"\nKMeans кластеризация (k=2):")
print(f"  Silhouette={sil_real:.4f}  ARI={ari_real:.4f}  AMI={ami_real:.4f}")
print(f"  ARI≈0.09 — кластеры НЕ совпадают с делением по цене.")
print(f"  KMeans сгруппировал квартиры по расположению, а не по цене.")


# ============================================================
# ГРАФИКИ
# ============================================================

# --- График 1: Предсказанные vs Истинные значения ---
# Если бы модель была идеальной — все точки лежали бы на красной линии
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(y_val, y_pred_real_raw, alpha=0.3, s=5, color='steelblue')
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
plt.xlabel('Истинная цена (руб)')
plt.ylabel('Предсказанная цена (руб)')
plt.title(f'Lasso — сырые данные\nR²={r2_score(y_val, y_pred_real_raw):.4f}')

plt.subplot(1, 2, 2)
plt.scatter(y_val, y_pred_real_scaled, alpha=0.3, s=5, color='darkorange')
plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--', lw=2)
plt.xlabel('Истинная цена (руб)')
plt.ylabel('Предсказанная цена (руб)')
plt.title(f'Lasso — масштабированные данные\nR²={r2_score(y_val, y_pred_real_scaled):.4f}')

plt.tight_layout()
plt.savefig('plot1.png', dpi=100)
plt.show()


# --- График 2: Гистограммы остатков ---
# Остаток = истинная цена − предсказанная цена
# Идеально: все остатки около нуля (симметричный узкий столбец)
# Правый хвост = дорогие квартиры, которые модель недооценивает

residuals_raw    = y_val - y_pred_real_raw
residuals_scaled = y_val - y_pred_real_scaled

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.hist(residuals_raw, bins=40, edgecolor='black', color='steelblue')
plt.xlabel('Остаток (руб)')
plt.ylabel('Частота')
plt.title('Остатки Lasso — сырые данные')

plt.subplot(1, 2, 2)
plt.hist(residuals_scaled, bins=40, edgecolor='black', color='darkorange')
plt.xlabel('Остаток (руб)')
plt.ylabel('Частота')
plt.title('Остатки Lasso — масштабированные данные')

plt.tight_layout()
plt.savefig('plot2.png', dpi=100)
plt.show()


# --- График 3: Кластеры KMeans через PCA ---
# PCA сжимает много признаков до 2-х главных "направлений" для рисования
# PC1 и PC2 — это не конкретные признаки, а их комбинации

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_all_scaled)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters_real, cmap='viridis', alpha=0.4, s=5)
plt.title('KMeans кластеры (PCA)\n(что нашёл алгоритм)')
plt.xlabel('PC1')
plt.ylabel('PC2')

plt.subplot(1, 2, 2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_bin_real, cmap='coolwarm', alpha=0.4, s=5)
plt.title('Истинные метки: дешёвые/дорогие (PCA)\n(синий=дешёвые, красный=дорогие)')
plt.xlabel('PC1')
plt.ylabel('PC2')

plt.tight_layout()
plt.savefig('plot3.png', dpi=100)
plt.show()


# ============================================================
# СВОДНАЯ ТАБЛИЦА
# ============================================================

print("\n" + "=" * 60)
print("СВОДНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
print("=" * 60)

results = pd.DataFrame({
    'Датасет':   ['Синтетический', 'Синтетический', 'Реальный',       'Реальный'],
    'Данные':    ['Сырые',         'Масштабированные', 'Сырые',        'Масштабированные'],
    'R²':        [r2_score(y_val, y_pred_raw),
                  r2_score(y_val, y_pred_scaled),
                  r2_score(y_val, y_pred_real_raw),
                  r2_score(y_val, y_pred_real_scaled)],
    'RMSE':      [np.sqrt(mean_squared_error(y_val, y_pred_raw)),
                  np.sqrt(mean_squared_error(y_val, y_pred_scaled)),
                  np.sqrt(mean_squared_error(y_val, y_pred_real_raw)),
                  np.sqrt(mean_squared_error(y_val, y_pred_real_scaled))],
    'MAE':       [mean_absolute_error(y_val, y_pred_raw),
                  mean_absolute_error(y_val, y_pred_scaled),
                  mean_absolute_error(y_val, y_pred_real_raw),
                  mean_absolute_error(y_val, y_pred_real_scaled)],
})
print(results.to_string(index=False))

print("\nКластеризация KMeans (k=2):")
clusters_df = pd.DataFrame({
    'Датасет':    ['Синтетический', 'Реальный'],
    'Silhouette': [sil_syn,  sil_real],
    'ARI':        [ari_syn,  ari_real],
    'AMI':        [ami_syn,  ami_real]
})
print(clusters_df.to_string(index=False))
