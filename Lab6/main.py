import os
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from pyod.models.lof import LOF


# Ex 1
def load_graph(path, max_rows=1500):
    G = nx.Graph()
    with open(path) as f:
        rows = 0
        for line in f:
            if line.startswith("#"):
                continue
            u, v = line.split()
            if G.has_edge(u, v):
                G[u][v]["weight"] += 1
            else:
                G.add_edge(u, v, weight=1)
            rows += 1
            if rows == max_rows:
                break
    return G


G = load_graph("ca-AstroPh.txt")


def ego_features(node):
    ego = nx.ego_graph(G, node, radius=1)
    n = ego.number_of_nodes() - 1
    e = ego.number_of_edges()
    w = ego.size(weight="weight")
    A = nx.to_numpy_array(ego, weight="weight")
    lam = np.linalg.eigvalsh(A).max()
    return node, n, e, w, lam


def graph_features(graph, weight_attr="weight"):
    feats = {}
    for node in graph.nodes():
        ego = nx.ego_graph(graph, node, radius=1)
        n = ego.number_of_nodes() - 1
        e = ego.number_of_edges()
        w = ego.size(weight=weight_attr)
        A = nx.to_numpy_array(ego, weight=weight_attr)
        lam = np.linalg.eigvalsh(A).max()
        feats[node] = (n, e, w, lam)
    return feats


def powerlaw_score(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    reg = LinearRegression().fit(np.log(x).reshape(-1, 1), np.log(y))
    pred = np.exp(reg.predict(np.log(x).reshape(-1, 1)))
    return (np.maximum(y, pred) / np.minimum(y, pred)) * np.log(np.abs(y - pred) + 1)


if __name__ == "__main__":
    nodes = list(G.nodes())
    with Pool(24) as pool:
        feats = pool.map(ego_features, nodes)

    for node, n, e, w, lam in feats:
        G.nodes[node]["N"] = n
        G.nodes[node]["E"] = e
        G.nodes[node]["W"] = w
        G.nodes[node]["lambda"] = lam

    N = np.array([G.nodes[n]["N"] for n in nodes])
    E = np.array([G.nodes[n]["E"] for n in nodes])

    reg = LinearRegression().fit(np.log(N).reshape(-1, 1), np.log(E))
    pred = np.exp(reg.predict(np.log(N).reshape(-1, 1)))
    score = (np.maximum(E, pred) / np.minimum(E, pred)) * np.log(np.abs(E - pred) + 1)

    order = np.argsort(score)[::-1]
    top = set(np.array(nodes)[order[:10]])

    colors = ["red" if n in top else "skyblue" for n in G.nodes()]
    plt.figure(figsize=(10, 8))
    nx.draw(G, node_color=colors, node_size=15, edge_color="gray", width=0.3)
    plt.title("Ex 1 - OddBall scores on AstroPh")
    plt.savefig("01_ex_1_oddball.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Ex 1 top 10:", [(n, round(score[i], 2)) for i, n in enumerate(np.array(nodes)[order[:10]])])

    # add the LOF score for (E, N)
    features = StandardScaler().fit_transform(np.column_stack([E, N]))
    lof = LOF(contamination=0.1).fit(features)
    lof_score = lof.decision_function(features)

    def normalize(x):
        return (x - x.min()) / (x.max() - x.min())

    final_score = normalize(score) + normalize(lof_score)
    order = np.argsort(final_score)[::-1]
    top = set(np.array(nodes)[order[:10]])

    colors = ["red" if n in top else "skyblue" for n in G.nodes()]
    plt.figure(figsize=(10, 8))
    nx.draw(G, node_color=colors, node_size=15, edge_color="gray", width=0.3)
    plt.title("Ex 1 - OddBall + LOF scores on AstroPh")
    plt.savefig("02_ex_1_oddball_lof.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Ex 1 + LOF top 10:", [n for n in np.array(nodes)[order[:10]]])

    # Ex 2 - cliques
    rng = np.random.default_rng(0)
    g_reg = nx.random_regular_graph(3, 100, seed=0)
    g_cliques = nx.connected_caveman_graph(10, 20)
    merged = nx.union(g_reg, g_cliques, rename=("G", "H"))
    m_nodes = list(merged.nodes())
    for _ in range(20):
        u, v = rng.choice(m_nodes, 2, replace=False)
        merged.add_edge(u, v)
    while not nx.is_connected(merged):
        comps = list(nx.connected_components(merged))
        merged.add_edge(rng.choice(list(comps[0])), rng.choice(list(comps[1])))

    feats = graph_features(merged)
    n_vals = np.array([feats[n][0] for n in merged.nodes()])
    e_vals = np.array([feats[n][1] for n in merged.nodes()])
    score = powerlaw_score(n_vals, e_vals)
    top = set(np.array(list(merged.nodes()))[np.argsort(score)[::-1][:10]])

    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(merged, seed=1)
    colors = ["red" if n in top else "skyblue" for n in merged.nodes()]
    nx.draw(merged, pos=pos, node_color=colors, node_size=20, edge_color="gray", width=0.4)
    plt.title("Ex 2 - cliques detected with OddBall")
    plt.savefig("03_ex_2_cliques.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Ex 2 clique nodes:", list(top))

    # Ex 2 - heavy vicinity
    g1 = nx.random_regular_graph(3, 100, seed=1)
    g2 = nx.random_regular_graph(5, 100, seed=2)
    heavy = nx.union(g1, g2, rename=("A", "B"))
    for u, v in heavy.edges():
        heavy[u][v]["weight"] = 1
    chosen = rng.choice(list(heavy.nodes()), 2, replace=False)
    for node in chosen:
        ego = nx.ego_graph(heavy, node, radius=1)
        for u, v in ego.edges():
            heavy[u][v]["weight"] += 10

    feats = graph_features(heavy)
    e_vals = np.array([feats[n][1] for n in heavy.nodes()])
    w_vals = np.array([feats[n][2] for n in heavy.nodes()])
    score = powerlaw_score(e_vals, w_vals)
    top = set(np.array(list(heavy.nodes()))[np.argsort(score)[::-1][:4]])

    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(heavy, seed=1)
    colors = ["red" if n in top else "skyblue" for n in heavy.nodes()]
    nx.draw(heavy, pos=pos, node_color=colors, node_size=20, edge_color="gray", width=0.4)
    plt.title("Ex 2 - heavy vicinity detected with OddBall")
    plt.savefig("04_ex_2_heavy_vicinity.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Ex 2 heavy nodes:", list(top), "chosen:", list(chosen))
