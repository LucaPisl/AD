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
from scipy.io import loadmat
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
from torch_geometric.utils.convert import from_scipy_sparse_matrix
from sklearn.metrics import roc_auc_score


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


class Encoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.conv1 = GCNConv(in_dim, 128)
        self.conv2 = GCNConv(128, 64)

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        return torch.relu(self.conv2(x, edge_index))


class AttrDecoder(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.conv1 = GCNConv(64, 128)
        self.conv2 = GCNConv(128, out_dim)

    def forward(self, z, edge_index):
        z = torch.relu(self.conv1(z, edge_index))
        return self.conv2(z, edge_index)


class StructDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = GCNConv(64, 64)

    def forward(self, z, edge_index):
        z = torch.relu(self.conv(z, edge_index))
        return z @ z.T


class GraphAutoencoder(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.encoder = Encoder(in_dim)
        self.attr_decoder = AttrDecoder(in_dim)
        self.struct_decoder = StructDecoder()

    def forward(self, x, edge_index):
        z = self.encoder(x, edge_index)
        x_hat = self.attr_decoder(z, edge_index)
        a_hat = self.struct_decoder(z, edge_index)
        return x_hat, a_hat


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

    # Ex 3 - graph autoencoder on ACM
    torch.set_num_threads(24)
    data = loadmat("ACM.mat")
    x_sp = data["Attributes"].tocsr()
    adj_sp = data["Network"].tocsr()
    x = torch.tensor(x_sp.toarray(), dtype=torch.float32)
    y = data["Label"].ravel()
    edge_index, edge_weight = from_scipy_sparse_matrix(adj_sp)

    # GPU is mostly used by something else, so only use it if there is room
    free_gpu = torch.cuda.mem_get_info()[0] if torch.cuda.is_available() else 0
    device = torch.device("cuda" if free_gpu > 8 * 2**30 else "cpu")
    print("Ex 3 device:", device)
    x = x.to(device)
    edge_index = edge_index.to(device)
    edge_weight = edge_weight.to(device)

    model = GraphAutoencoder(x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    alpha = 0.8
    epochs = 10
    losses = []
    aucs = []
    normA2 = float(adj_sp.multiply(adj_sp).sum())
    rowA2 = np.asarray(adj_sp.multiply(adj_sp).sum(axis=1)).ravel()

    for epoch in range(epochs):
        optimizer.zero_grad()
        z = model.encoder(x, edge_index)
        x_hat = model.attr_decoder(z, edge_index)
        z_struct = torch.relu(model.struct_decoder.conv(z, edge_index))

        # compute ||A - Z Z^T||^2 without building the huge dense matrix
        attr_loss = torch.sum((x - x_hat) ** 2)
        gram = z_struct.T @ z_struct
        trace_term = torch.sum((z_struct[edge_index[0]] * z_struct[edge_index[1]]).sum(dim=1) * edge_weight)
        struct_loss = normA2 + torch.sum(gram * gram) - 2 * trace_term
        loss = alpha * attr_loss + (1 - alpha) * struct_loss
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if (epoch + 1) % 5 == 0:
            with torch.no_grad():
                attr_err = torch.sum((x - x_hat) ** 2, dim=1).cpu().numpy()
                z_np = z_struct.cpu().numpy()
                gram_np = z_np.T @ z_np
                az = adj_sp.dot(z_np)
                struct_err = (rowA2 + np.sum((z_np @ gram_np) * z_np, axis=1)
                              - 2 * np.sum(az * z_np, axis=1))
                scores = alpha * attr_err + (1 - alpha) * struct_err
                auc = roc_auc_score(y, scores)
            aucs.append(auc)
            print("Epoch", epoch + 1, "loss:", round(loss.item(), 1), "AUC:", round(auc, 4))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(losses)
    axes[0].set_title("Ex 3 - training loss")
    axes[0].set_xlabel("epoch")
    axes[1].plot(range(5, epochs + 1, 5), aucs, marker="o")
    axes[1].set_title("Ex 3 - ROC AUC")
    axes[1].set_xlabel("epoch")
    plt.tight_layout()
    plt.savefig("05_ex_3_gae.png", dpi=150)
    plt.close()
