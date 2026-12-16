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
