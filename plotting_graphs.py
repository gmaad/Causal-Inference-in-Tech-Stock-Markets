import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm

NAMES = {
    0: "APPL", 1: "CSCO", 2: "DEL", 3: "EMC", 4: "GOG", 5: "HP",
    6: "INT", 7: "MSFT", 8: "ORC", 9: "IBM", 10: "TXN", 11: "XRX"
}

GRAPH_STYLE = dict(
    node_size=500,
    node_color="#ffe0b3",
    font_size=7,
    font_weight='bold',
    arrowsize=12,
    edge_color='black'
)

def plot_MWDST(G, title, labels=NAMES):
    pos = nx.kamada_kawai_layout(G)
    plt.figure(figsize=(10, 8))

    nx.draw_networkx_nodes(G, pos,
                           node_color=GRAPH_STYLE["node_color"],
                           edgecolors="black",
                           linewidths=1,
                           node_size=GRAPH_STYLE["node_size"])

    nx.draw_networkx_labels(G, pos,
                            labels=labels,
                            font_size=GRAPH_STYLE["font_size"],
                            font_weight=GRAPH_STYLE["font_weight"])
    ax = plt.gca()
    cmap = cm.get_cmap("tab20", len(G.nodes))
    edge_colors = [cmap(u % cmap.N) for u, v in G.edges()]

    nx.draw_networkx_edges(
        G, pos,
        edge_color=edge_colors,
        arrows=True,
        arrowstyle='-|>',
        arrowsize=GRAPH_STYLE["arrowsize"],
        connectionstyle="arc3,rad=0.1",
        width=1
    )

    plt.title(title, fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

def MWDST(DI):
    G = nx.DiGraph()
    n = DI.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j:
                G.add_edge(i, j, weight=DI[i, j])
    return nx.maximum_spanning_arborescence(G)

def plot_data(data, ind, names=NAMES):
    data_reshaped = data.reshape(-1, data.shape[2])
    plt.plot(data_reshaped[:, ind])
    plt.title(f"Log-price {names[ind]} over time")
    plt.xlabel("Time (2-minute steps)")
    plt.ylabel("Log-price")
    plt.show()

def plot_graph_fancy(A, tit, labels=NAMES):
    G = nx.DiGraph()
    n = A.shape[0]

    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if A[i, j] == 1:
                G.add_edge(i, j, weight=1)

    pos = nx.spring_layout(G, seed=42, k=3)

    nx.draw_networkx_nodes(G, pos,
                           node_color=GRAPH_STYLE["node_color"],
                           edgecolors="black",
                           linewidths=0.5,
                           node_size=GRAPH_STYLE["node_size"])

    nx.draw_networkx_labels(G, pos,
                            labels=labels,
                            font_size=GRAPH_STYLE["font_size"],
                            font_weight=GRAPH_STYLE["font_weight"])

    cmap = cm.get_cmap("tab20", n)
    edge_colors = [cmap(i % cmap.N) for i, j in G.edges()]

    nx.draw_networkx_edges(
        G, pos,
        edge_color=edge_colors,
        arrows=True,
        arrowstyle='-|>',
        arrowsize=GRAPH_STYLE["arrowsize"],
        connectionstyle="arc3,rad=0.1",
        width=1
    )

    plt.title(tit, fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

