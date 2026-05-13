# utils/utils.py

import numpy as np
import scipy.stats
from pynndescent import NNDescent
from scipy.sparse import csr_matrix
from sklearn.neighbors import KNeighborsClassifier
from tqdm.auto import tqdm


def build_knn_graph(
    X: np.ndarray,
    n_neighbors: int = 15,
    metric: str = "euclidean",
):
    print(f"Building fast Approximate KNN graph (N={len(X)}, neighbors={n_neighbors})...")

    index = NNDescent(
        X,
        n_neighbors=n_neighbors + 1,
        metric=metric,
        n_jobs=-1,
    )
    indices, distances = index.neighbor_graph

    n_samples = X.shape[0]
    col_indices = indices[:, 1:].flatten()
    row_indices = np.repeat(np.arange(n_samples), n_neighbors)
    dists = distances[:, 1:].flatten()

    similarities = 1.0 / (1.0 + dists)

    adj = csr_matrix(
        (similarities, (row_indices, col_indices)),
        shape=(n_samples, n_samples),
    )

    conn = (adj > 0).astype(int)
    sym_mask = (conn + conn.T) > 0
    sym_graph = adj.multiply(sym_mask)

    sym_graph.setdiag(0)
    sym_graph.eliminate_zeros()

    return sym_graph.tocsr()


def get_threshold(
    pheros: np.ndarray,
    tau_min: float = 0.01,
    tau_max: float = 10.0,
    method: str = "otsu",
    target_p: float = 50.0,
) -> tuple[float, float]:
    active_mask = (pheros > tau_min + 1e-5) & (pheros < tau_max - 1e-5)
    active_pheros = pheros[active_mask]

    if len(active_pheros) == 0:
        cutoff_val = float(np.percentile(pheros, 95.0))
        calc_p = float(scipy.stats.percentileofscore(pheros, cutoff_val))
        return calc_p, cutoff_val

    if method == "percentile":
        cutoff_val = float(np.percentile(active_pheros, target_p))

    elif method == "otsu":
        counts, bin_edges = np.histogram(active_pheros, bins=100)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        weight1 = np.cumsum(counts)
        weight2 = np.cumsum(counts[::-1])[::-1]

        mean1 = np.cumsum(counts * bin_centers) / (weight1 + 1e-9)
        mean2 = (np.cumsum((counts * bin_centers)[::-1]) / (weight2[::-1] + 1e-9))[::-1]

        variance_between = weight1[:-1] * weight2[1:] * (mean1[:-1] - mean2[1:]) ** 2
        idx = np.argmax(variance_between)
        cutoff_val = float(bin_centers[idx])

    elif method == "mean":
        cutoff_val = float(np.mean(active_pheros) + np.std(active_pheros))

    else:
        raise ValueError(f"Unknown threshold method: {method}")

    calc_percentile = float(scipy.stats.percentileofscore(pheros, cutoff_val))

    return calc_percentile, cutoff_val


def absorb_noise(
    X: np.ndarray,
    labels: np.ndarray,
    min_cluster_size: int = 50,
    metric: str = "euclidean",
    n_neighbors: int = 15,
    batch_size: int = 100_000,
) -> np.ndarray:
    """Абсорбирует весь шум: метки -1 и малые кластеры."""
    print(f"Подготовка к абсорбции (min_size={min_cluster_size}, n_neighbors={n_neighbors})...")

    unique_labels, counts = np.unique(labels, return_counts=True)
    is_core = np.isin(labels, unique_labels[(counts >= min_cluster_size) & (unique_labels >= 0)])
    is_noise = ~is_core

    if is_core.sum() == 0:
        print("Внимание: ядра кластеров не найдены. Абсорбция невозможна.")
        return labels.copy()

    if not np.any(is_noise):
        print("Шум не найден, пропуск абсорбции.")
        return labels.copy()

    core_labels = labels[is_core]
    print(f"Обучение KNN на {is_core.sum():,} точках-ядрах...")
    knn = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights="distance",
        metric=metric,
        n_jobs=-1,
    )
    knn.fit(X[is_core], core_labels)

    new_labels = labels.copy()
    noise_indices = np.where(is_noise)[0]

    print(f"Абсорбция {len(noise_indices):,} точек батчами по {batch_size:,}...")
    for i in tqdm(range(0, len(noise_indices), batch_size), desc="Абсорбция"):
        batch_idx = noise_indices[i : i + batch_size]
        new_labels[batch_idx] = knn.predict(X[batch_idx])

    print("Абсорбция завершена.")
    return new_labels


def absorb_noise_selective(
    X: np.ndarray,
    labels: np.ndarray,
    min_cluster_size: int = 50,
    metric: str = "euclidean",
    n_neighbors: int = 1,
    distance_threshold: float = 0.5,
    batch_size: int = 100_000,
) -> np.ndarray:
    """Щадящая абсорбция: только малые кластеры (не -1) и только если
    расстояние до ближайшего ядра не превышает distance_threshold."""
    print(f"Подготовка к селективной абсорбции (min_size={min_cluster_size}, threshold={distance_threshold})...")

    unique_labels, counts = np.unique(labels, return_counts=True)
    is_core = np.isin(labels, unique_labels[(counts >= min_cluster_size) & (unique_labels >= 0)])

    small_cluster_ids = unique_labels[(counts < min_cluster_size) & (unique_labels >= 0)]
    is_absorbable = np.isin(labels, small_cluster_ids)  # label==-1 не трогаем

    if is_core.sum() == 0:
        print("Внимание: ядра кластеров не найдены. Абсорбция невозможна.")
        return labels.copy()

    if not np.any(is_absorbable):
        print("Малых кластеров не найдено, пропуск абсорбции.")
        return labels.copy()

    core_labels = labels[is_core]
    print(f"Обучение KNN на {is_core.sum():,} точках-ядрах...")
    knn = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights="distance",
        metric=metric,
        n_jobs=-1,
    )
    knn.fit(X[is_core], core_labels)

    new_labels = labels.copy()
    absorb_indices = np.where(is_absorbable)[0]

    total_absorbed = 0
    print(f"Абсорбция {len(absorb_indices):,} точек батчами по {batch_size:,}...")
    for i in tqdm(range(0, len(absorb_indices), batch_size), desc="Абсорбция"):
        batch_idx = absorb_indices[i : i + batch_size]

        dists, neighbor_idx = knn.kneighbors(X[batch_idx], n_neighbors=1)
        within_threshold = dists.flatten() < distance_threshold

        predicted = core_labels[neighbor_idx.flatten()]

        new_labels[batch_idx[within_threshold]] = predicted[within_threshold]

        total_absorbed += int(within_threshold.sum())

    print(f"Абсорбция завершена. Точек вне порога (оставлены): {len(absorb_indices) - total_absorbed:,}")
    return new_labels


def absorb_noise_fast(
    X: np.ndarray,
    labels: np.ndarray,
    valid_clusters: np.ndarray,
    batch_size: int = 50_000,
) -> np.ndarray:
    from sklearn.metrics.pairwise import cosine_similarity

    # Центроиды крупных кластеров
    print("Вычисление центроидов...")
    centroids = np.array([X[labels == cid].mean(axis=0) for cid in tqdm(valid_clusters, desc="Центроиды")])
    cluster_ids = np.array(valid_clusters)

    is_noise = ~np.isin(labels, valid_clusters)
    noise_indices = np.where(is_noise)[0]

    labels_copy = labels.copy()

    print(f"Абсорбция {len(noise_indices):,} точек батчами по {batch_size:,}...")
    for i in tqdm(range(0, len(noise_indices), batch_size), desc="Абсорбция"):
        batch_idx = noise_indices[i : i + batch_size]
        sims = cosine_similarity(X[batch_idx], centroids)
        labels_copy[batch_idx] = cluster_ids[np.argmax(sims, axis=1)]

    return labels_copy


def absorb_via_graph(
    graph: csr_matrix,
    labels: np.ndarray,
    valid_clusters: np.ndarray,
    batch_size: int = 200_000,
) -> np.ndarray:
    """Абсорбция через готовый KNN-граф - без KNN-классификатора."""
    new_labels = labels.copy()
    is_core = np.isin(new_labels, valid_clusters)
    noise_indices = np.where(~is_core)[0]

    # cluster_id → индекс в матрице голосования
    n_clusters = len(valid_clusters)
    max_label = int(new_labels.max()) + 1
    cluster_to_idx = np.full(max_label, -1, dtype=np.int32)
    for i, c in enumerate(valid_clusters):
        cluster_to_idx[c] = i

    print(f"Абсорбция {len(noise_indices):,} точек через граф...")
    unresolved = []

    for i in tqdm(range(0, len(noise_indices), batch_size), desc="Абсорбция"):
        batch = noise_indices[i : i + batch_size]
        sub = graph[batch]

        col_idx = sub.indices
        weights = sub.data.astype(np.float32)
        row_idx = np.repeat(np.arange(len(batch)), np.diff(sub.indptr))

        # только ребра до валидных ядер
        valid_edge = is_core[col_idx]
        if not valid_edge.any():
            unresolved.extend(batch.tolist())
            continue

        r = row_idx[valid_edge]
        c = cluster_to_idx[new_labels[col_idx[valid_edge]]]
        w = weights[valid_edge]

        vote_mat = csr_matrix((w, (r, c)), shape=(len(batch), n_clusters))

        has_vote = np.diff(vote_mat.indptr) > 0
        assigned = np.array(vote_mat.argmax(axis=1)).flatten()

        new_labels[batch[has_vote]] = valid_clusters[assigned[has_vote]]
        unresolved.extend(batch[~has_vote].tolist())

    if unresolved:
        print(f"Неразрешенных точек (нет валидных соседей): {len(unresolved):,}")

    return new_labels


def absorb_via_graph_iterative(
    graph: csr_matrix,
    labels: np.ndarray,
    valid_clusters: np.ndarray,
    batch_size: int = 200_000,
    max_iterations: int = 20,
) -> np.ndarray:
    new_labels = labels.copy()

    max_label = int(new_labels.max()) + 1
    cluster_to_idx = np.full(max_label, -1, dtype=np.int32)
    for i, c in enumerate(valid_clusters):
        cluster_to_idx[c] = i
    n_clusters = len(valid_clusters)

    for iteration in range(max_iterations):
        is_resolved = np.isin(new_labels, valid_clusters)
        noise_indices = np.where(~is_resolved)[0]

        if len(noise_indices) == 0:
            print(f"Итерация {iteration}: все точки разрешены.")
            break

        newly_resolved = 0

        for i in tqdm(
            range(0, len(noise_indices), batch_size),
            desc=f"Итерация {iteration + 1}",
            leave=False,
        ):
            batch = noise_indices[i : i + batch_size]
            sub = graph[batch]

            col_idx = sub.indices
            weights = sub.data.astype(np.float32)
            row_idx = np.repeat(np.arange(len(batch)), np.diff(sub.indptr))

            valid_edge = is_resolved[col_idx]
            if not valid_edge.any():
                continue

            r = row_idx[valid_edge]
            neighbor_labels = new_labels[col_idx[valid_edge]]
            c = cluster_to_idx[neighbor_labels]
            w = weights[valid_edge]

            vote_mat = csr_matrix((w, (r, c)), shape=(len(batch), n_clusters))
            has_vote = np.diff(vote_mat.indptr) > 0
            assigned = np.array(vote_mat.argmax(axis=1)).flatten()

            new_labels[batch[has_vote]] = valid_clusters[assigned[has_vote]]
            newly_resolved += has_vote.sum()

        print(
            f"Итерация {iteration + 1}: разрешено {newly_resolved:,} точек, "
            f"осталось {len(noise_indices) - newly_resolved:,}"
        )

        if newly_resolved == 0:
            print("Прогресс остановился - дальнейшие итерации бесполезны.")
            break

    still_noise = (~np.isin(new_labels, valid_clusters)).sum()
    if still_noise:
        print(f"Неразрешенных после всех итераций: {still_noise:,}")

    return new_labels
