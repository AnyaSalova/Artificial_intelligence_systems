import numpy as np
import random  # используется в my_kmeans
import time
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


# ---------------------- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ----------------------

def distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def wcss(cities, labels, centroids):
    return sum(distance(cities[i], centroids[labels[i]]) ** 2 for i in range(len(cities)))


# ---------------------- АВТОМАТИЧЕСКИЙ ВЫБОР K (метод локтя) ----------------------

def find_optimal_k(cities, max_K=10):
    cities_arr = np.array(cities)
    max_K = min(max_K, len(set(map(tuple, cities_arr))) - 1)
    if max_K < 2:
        return 1, [0]

    wcss_values = []
    for k in range(1, max_K + 1):
        km = KMeans(n_clusters=k, n_init='auto', random_state=42)
        km.fit(cities_arr)
        wcss_values.append(km.inertia_)

    first = (1, wcss_values[0])
    last = (max_K, wcss_values[-1])
    max_dist, opt_k = -1, 1
    for k in range(2, max_K + 1):
        x0, y0 = k, wcss_values[k - 1]
        area = abs((last[0] - first[0]) * (first[1] - y0) - (first[0] - x0) * (last[1] - first[1]))
        base = np.hypot(last[0] - first[0], last[1] - first[1])
        dist = area / base if base != 0 else 0
        if dist > max_dist:
            max_dist, opt_k = dist, k

    return opt_k, wcss_values


# ---------------------- 1. АЛГОРИТМИЧЕСКАЯ ГРУППИРОВКА (single-linkage по порогу расстояния) ----------------------

def algo_clustering(cities):
    """
    Кластеризация по порогу расстояния (single-linkage):
    два города попадают в один кластер, если расстояние между ними меньше порога.
    Порог = среднее расстояние между всеми парами точек * 0.5 (подбирается автоматически).
    """
    cities_arr = np.array(cities)
    n = len(cities_arr)

    # Автоматический подбор порога: половина среднего попарного расстояния
    all_dists = [distance(cities_arr[i], cities_arr[j])
                 for i in range(n) for j in range(i + 1, n)]
    threshold = np.mean(all_dists) * 0.5

    # Union-Find для объединения точек в кластеры
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    # Объединяем все пары точек, расстояние между которыми меньше порога
    for i in range(n):
        for j in range(i + 1, n):
            if distance(cities_arr[i], cities_arr[j]) < threshold:
                union(i, j)

    # Переводим корни Union-Find в последовательные метки кластеров
    root_to_label = {}
    labels = np.empty(n, dtype=int)
    for i in range(n):
        root = find(i)
        if root not in root_to_label:
            root_to_label[root] = len(root_to_label)
        labels[i] = root_to_label[root]

    opt_k = len(root_to_label)
    centroids_arr = np.array([
        cities_arr[labels == k].mean(axis=0) for k in range(opt_k)
    ])

    print(f"  algo_clustering:  автоматически выбрано K={opt_k} (порог расстояния={threshold:.2f})")
    return labels, centroids_arr, opt_k, None


# ---------------------- 2. РУЧНОЙ K-MEANS ----------------------

def my_kmeans(cities, max_iter=100):
    cities_arr = np.array(cities)
    K, wcss_elbow = find_optimal_k(cities_arr)
    print(f"  my_kmeans:        автоматически выбрано K={K}")

    idx = random.sample(range(len(cities_arr)), K)
    centroids = cities_arr[idx].astype(float)

    for _ in range(max_iter):
        labels = np.array([np.argmin([distance(c, cen) for cen in centroids]) for c in cities_arr])
        new = np.zeros_like(centroids)
        for k in range(K):
            cluster = cities_arr[labels == k]
            new[k] = np.mean(cluster, axis=0) if len(cluster) > 0 else centroids[k]
        if np.allclose(centroids, new):
            break
        centroids = new

    return labels, centroids, K, wcss_elbow


# ---------------------- 3. SKLEARN K-MEANS ----------------------

def sklearn_kmeans(cities):
    cities_arr = np.array(cities)
    K, wcss_elbow = find_optimal_k(cities_arr)
    print(f"  sklearn_kmeans:   автоматически выбрано K={K}")

    kmeans = KMeans(n_clusters=K, n_init='auto', random_state=42)
    kmeans.fit(cities_arr)
    return kmeans.labels_, kmeans.cluster_centers_, K, wcss_elbow


# ---------------------- ТЕСТИРОВАНИЕ И ВИЗУАЛИЗАЦИЯ ----------------------

def test_methods(cities, name):
    cities_arr = np.array(cities)
    print(f"\n{name}: N={len(cities_arr)}")
    methods = [algo_clustering, my_kmeans, sklearn_kmeans]
    results = []

    for method in methods:
        try:
            start = time.time()
            labels, cents, opt_k, wcss_elbow = method(cities_arr)
            elapsed = time.time() - start
            w = wcss(cities_arr, labels, cents)
            results.append((method.__name__, labels, cents, elapsed, w, opt_k, wcss_elbow))
            print(f"  {method.__name__:15} время={elapsed:.4f}с  WCSS={w:.1f}")
        except Exception as e:
            print(f"  {method.__name__:15} ОШИБКА: {str(e)}")
            return

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    fig.suptitle(name, fontsize=16)

    # Верхний ряд — кластеры
    for ax, (mname, labels, cents, _, _, opt_k, _) in zip(axes[0], results):
        K = len(cents)
        colors = plt.cm.tab10(np.linspace(0, 1, max(K, 1)))
        ax.set_title(f"{mname} (K={K})")
        for k in range(K):
            pts = cities_arr[labels == k]
            if len(pts) > 0:
                ax.scatter(pts[:, 0], pts[:, 1], color=colors[k], alpha=0.6, s=50)
        ax.scatter(cents[:, 0], cents[:, 1], c='black', marker='X', s=200, label='Центроиды')
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.legend()

    # Нижний ряд — метод локтя для my_kmeans и sklearn; первая ячейка — пустая (algo не использует локоть)
    axes[1][0].axis('off')
    elbow_results = [
        (mname, opt_k, wcss_elbow)
        for mname, _, _, _, _, opt_k, wcss_elbow in results
        if wcss_elbow is not None
    ]

    for ax, (mname, opt_k, wcss_elbow) in zip(axes[1][1:], elbow_results):
        K_range = range(1, len(wcss_elbow) + 1)
        ax.plot(list(K_range), wcss_elbow, 'bo-', linewidth=2, markersize=8)
        ax.axvline(x=opt_k, color='r', linestyle='--', label=f'Оптимальное K={opt_k}')
        ax.scatter(opt_k, wcss_elbow[opt_k - 1], color='red', s=150, zorder=5)
        ax.set_title(f"{mname} — метод локтя")
        ax.set_xlabel("Количество кластеров (K)")
        ax.set_ylabel("WCSS")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.show()


# ---------------------- НАБОР ТЕСТОВ ----------------------

def run_all_tests():
    random.seed(42)
    np.random.seed(42)

    # Тест 1: Случайные 50 точек
    cities1 = np.random.rand(50, 2) * 50

    # Тест 2: 3 контрастных кластера
    from sklearn.datasets import make_blobs
    cities2, _ = make_blobs(n_samples=150, centers=3, cluster_std=0.8, random_state=42)

    # Тест 3: 5 плотных кластеров
    cities3, _ = make_blobs(n_samples=250, centers=5, cluster_std=1.5, random_state=42)

    # Тест 4: Два кластера разного размера
    c1 = np.random.multivariate_normal([20, 20], [[25, 0], [0, 25]], 40)
    c2 = np.random.multivariate_normal([70, 70], [[25, 0], [0, 25]], 15)
    cities4 = np.vstack([c1, c2])

    tests = [
        (cities1, "Тест 1: Случайные точки"),
        (cities2, "Тест 2: 3 контрастных кластера"),
        (cities3, "Тест 3: 5 плотных кластеров"),
        (cities4, "Тест 4: Два кластера разного размера"),
    ]

    for data, desc in tests:
        test_methods(data, desc)


if __name__ == "__main__":
    run_all_tests()