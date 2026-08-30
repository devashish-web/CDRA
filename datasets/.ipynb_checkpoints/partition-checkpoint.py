from community import community_louvain
import networkx as nx
from sklearn.preprocessing import LabelEncoder
import numpy as np
import torch
from torch_geometric.data import Data
import matplotlib.pyplot as plt



def get_subgraph_by_node(dataset, node_list):
    node_id_set = set(node_list)
    global_id_to_local_id = {}
    local_id_to_global_id = []
    local_edge_list = []
    for local_id, global_id in enumerate(node_list):
        global_id_to_local_id[global_id] = local_id
        local_id_to_global_id.append(global_id)

    for edge_id in range(dataset.edge_index.shape[1]):
        src = dataset.edge_index[0, edge_id].item()
        tgt = dataset.edge_index[1, edge_id].item()
        if src in node_id_set and tgt in node_id_set:
            local_id_src = global_id_to_local_id[src]
            local_id_tgt = global_id_to_local_id[tgt]
            local_edge_list.append((local_id_src, local_id_tgt))

    local_edge_index = torch.tensor(local_edge_list).t()
    if not local_edge_list:
        local_edge_index = torch.empty((2, 0), dtype=torch.int64)
    local_subgraph = Data(x=dataset.x[node_list], edge_index=local_edge_index, y=dataset.y[node_list])
    local_subgraph.global_map = local_id_to_global_id

    return local_subgraph

def louvain_partitioner(data, num_clients):
    G = nx.Graph()
    for i in range(data.num_nodes):
        G.add_node(i)
    edges = data.edge_index.numpy()
    for i in range(edges.shape[1]):
        G.add_edge(edges[0, i], edges[1, i])
    
    for i, feature in enumerate(data.x.numpy()):
        G.nodes[i]['feature'] = feature


    
    le = LabelEncoder()
    labels = le.fit_transform(data.y.numpy())
    for i, label in enumerate(labels):
        G.nodes[i]['label'] = label

    partition = community_louvain.best_partition(G)

   
    community_dict = {}
    for node, community in partition.items():
        if community not in community_dict:
            community_dict[community] = []
        community_dict[community].append(node)

    num_communities = len(community_dict)

    clients_nodes = [[] for _ in range(num_clients)]

    while len(community_dict) < num_communities:
        community_sizes = [len(community_dict[i]) for i in range(len(community_dict))]
        max_len = max(community_sizes)
        min_len = min(community_sizes)
        max_index = np.argmax(community_sizes)
        if max_len < 2 * min_len:
            min_len = max_len // 2
        max_len_nodes = community_dict[max_index]
        new_list_id = len(community_dict)
        community_dict[new_list_id] = max_len_nodes[:min_len]
        community_dict[max_index] = max_len_nodes[min_len:]
    community_sizes = [len(community_dict[i]) for i in range(len(community_dict))]
    community_ids = np.argsort(community_sizes)
    for comid in community_ids:
        clid = np.argmin([len(cs) for cs in clients_nodes])
        clients_nodes[clid].extend(community_dict[comid])

    clients_data = []
    for nodes in clients_nodes:
        node_map = {node: i for i, node in enumerate(nodes)}
        sub_edge_index = []
        for i in range(data.edge_index.size(1)):
            if data.edge_index[0, i].item() in node_map and data.edge_index[1, i].item() in node_map:
                sub_edge_index.append([node_map[data.edge_index[0, i].item()], node_map[data.edge_index[1, i].item()]])
        sub_edge_index = torch.tensor(sub_edge_index, dtype=torch.long).t().contiguous()


        sub_x = data.x[nodes]
        sub_y = data.y[nodes]
        sub_data = Data(x=sub_x, edge_index=sub_edge_index, y=sub_y)

        if hasattr(data, "train_mask"):
            train_mask = torch.zeros(len(nodes), dtype=torch.bool)
            for node in nodes:
                train_mask[node_map[node]] = data.train_mask[node]
            sub_data.train_mask = train_mask

        if hasattr(data, "val_mask"):
            val_mask = torch.zeros(len(nodes), dtype=torch.bool)
            for node in nodes:
                val_mask[node_map[node]] = data.val_mask[node]
            sub_data.val_mask = val_mask

        if hasattr(data, "test_mask"):
            test_mask = torch.zeros(len(nodes), dtype=torch.bool)
            for node in nodes:
                test_mask[node_map[node]] = data.test_mask[node]
            sub_data.test_mask = test_mask

        clients_data.append(sub_data)

    import matplotlib.pyplot as plt
    listy = data.y.tolist()
    num_classes = len(np.unique(listy))
    label_distribution = [[] for _ in range(num_classes)]
    for cid, client_data in enumerate(clients_data):
        for label in client_data.y:
            label_distribution[label].append(cid)
    plt.hist(label_distribution, stacked=True, label=range(num_classes))
    plt.xlabel("client_id")
    plt.ylabel("num_samples")
    plt.show()

    return clients_data


def dirichlet_partitioner1(data, num_clients, alpha, a, b):
    G = nx.Graph()
    for i in range(data.num_nodes):
        G.add_node(i)
    edges = data.edge_index.numpy()
    for i in range(edges.shape[1]):
        G.add_edge(edges[0, i], edges[1, i])

    for i, feature in enumerate(data.x.numpy()):
        G.nodes[i]['feature'] = feature


    le = LabelEncoder()
    labels = le.fit_transform(data.y.numpy())
    for i, label in enumerate(labels):
        G.nodes[i]['label'] = label

    labels = nx.get_node_attributes(G, 'label')
    unique_labels = list(set(labels.values()))
    num_classes = len(unique_labels)

    label_distribution = np.random.dirichlet([alpha]*num_clients, num_classes)
    class_indices = [[] for _ in range(num_classes)]
    for i in range(data.num_nodes):
        class_indices[data.y[i]].append(i)

    clients_nodes = [[] for _ in range(num_clients)]
    for k_idcs, fracs in zip(class_indices, label_distribution):
        for i, idcs in enumerate(np.split(k_idcs, (np.cumsum(fracs)[:-1] * len(k_idcs)).astype(int))):
            clients_nodes[i].extend(idcs)




    clients_data = []
    for nodes in clients_nodes:
        node_map = {node: i for i, node in enumerate(nodes)}

        sub_edge_index = []
        for i in range(data.edge_index.size(1)):
            if data.edge_index[0, i].item() in node_map and data.edge_index[1, i].item() in node_map:
                sub_edge_index.append([node_map[data.edge_index[0, i].item()], node_map[data.edge_index[1, i].item()]])
        sub_edge_index = torch.tensor(sub_edge_index, dtype=torch.long).t().contiguous()


        sub_x = data.x[nodes]
        sub_y = data.y[nodes]

        sub_data = Data(x=sub_x, edge_index=sub_edge_index, y=sub_y)

        if hasattr(data, "train_mask"):
            train_mask = torch.zeros(len(nodes), dtype=torch.bool)
            train_mask1 = data.train_mask.tolist()
            for node in nodes:

                train_mask[node_map[node]] = train_mask1[node]
            sub_data.train_mask = train_mask

        if hasattr(data, "val_mask"):
            val_mask = torch.zeros(len(nodes), dtype=torch.bool)
            val_mask1 = data.val_mask.tolist()
            for node in nodes:

                val_mask[node_map[node]] = val_mask1[node]
            sub_data.val_mask = val_mask

        if hasattr(data, "test_mask"):
            test_mask = torch.zeros(len(nodes), dtype=torch.bool)
            test_mask1 = data.test_mask.tolist()
            for node in nodes:

                test_mask[node_map[node]] = test_mask1[node]
            sub_data.test_mask = test_mask

        clients_data.append(sub_data)

    import matplotlib.pyplot as plt
    label_distribution = [[] for _ in range(num_classes)]
    for cid, client_data in enumerate(clients_data):
        for label in client_data.y:
            label_distribution[label].append(cid)
    plt.hist(label_distribution, stacked=True, label=range(num_classes))
    plt.xlabel("client_id")
    plt.ylabel("num_samples")
    plt.show()

    return clients_nodes


'''def dirichlet_partitioner(data, num_clients, alpha, least_samples, dirichlet_try_cnt):
    graph_labels = data.y.numpy()
    num_clients = num_clients
    unique_labels, label_counts = np.unique(graph_labels, return_counts=True)

    print(f"num_classes: {len(unique_labels)}")
    print(f"global label distribution: {label_counts}")

    min_size = 0
    K = len(unique_labels)
    N = graph_labels.shape[0]

    client_indices = [[] for _ in range(num_clients)]

    try_cnt = 0
    while min_size < least_samples:
        if try_cnt > dirichlet_try_cnt:
            print("alpha("+str(alpha)+") is too small, no solution")
            break

        client_indices = [[] for _ in range(num_clients)]
        for k in range(K):
            idx_k = np.where(graph_labels == k)[0]
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            proportions = np.array(
                [p * (len(idx_j) < N / num_clients) for p, idx_j in zip(proportions, client_indices)])
            proportions = proportions / proportions.sum()
            proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            client_indices = [idx_j + idx.tolist() for idx_j, idx in zip(client_indices, np.split(idx_k, proportions))]
            min_size = min([len(idx_j) for idx_j in client_indices])
        try_cnt += 1

    clients_data = []
    for nodes in client_indices:
        list.sort(nodes)
        node_map = {node: i for i, node in enumerate(nodes)}
        
        sub_edge_index = []
        for i in range(data.edge_index.size(1)):
            if data.edge_index[0, i].item() in node_map and data.edge_index[1, i].item() in node_map:
                sub_edge_index.append([node_map[data.edge_index[0, i].item()], node_map[data.edge_index[1, i].item()]])
        sub_edge_index = torch.tensor(sub_edge_index, dtype=torch.long).t().contiguous()


        sub_x = data.x[nodes]
        sub_y = data.y[nodes]

        sub_data = Data(x=sub_x, edge_index=sub_edge_index, y=sub_y)



        clients_data.append(sub_data)

    num_classes = len(unique_labels)
    import matplotlib.pyplot as plt
    label_distribution = [[] for _ in range(num_classes)]
    for cid, client_data in enumerate(clients_data):
        for label in client_data.y:
            label_distribution[label].append(cid)
    plt.hist(label_distribution, stacked=True, label=range(num_classes))
    plt.xlabel("client_id")
    plt.ylabel("num_samples")
    plt.show()

    return client_indices'''

def dirichlet_partitioner(
    data,
    num_clients,
    alpha,
    least_samples,
    dirichlet_try_cnt,
):
    """
    Partition graph nodes among clients using a label-based Dirichlet split.

    Returns
    -------
    client_indices : list[list[int]]
        client_indices[cid] contains the global node indices assigned
        to client cid.
    """
    if alpha <= 0:
        raise ValueError("alpha must be greater than zero.")

    # Works whether data.y has shape [N] or [N, 1].
    graph_labels = (
        data.y
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    num_nodes = graph_labels.shape[0]

    if least_samples * num_clients > num_nodes:
        raise ValueError(
            f"Cannot assign at least {least_samples} nodes to each of "
            f"{num_clients} clients with only {num_nodes} nodes."
        )

    unique_labels, encoded_labels, label_counts = np.unique(
        graph_labels,
        return_inverse=True,
        return_counts=True,
    )

    num_classes = len(unique_labels)

    print(f"num_classes: {num_classes}")
    print(f"global label distribution: {label_counts}")

    # Compute the indices for each class only once.
    # The original function repeated np.where() on every retry.
    class_indices = [
        np.flatnonzero(encoded_labels == class_id)
        for class_id in range(num_classes)
    ]

    average_client_size = num_nodes / num_clients
    client_indices = None
    client_sizes = None

    # +1 preserves the retry behaviour of the original function.
    for attempt in range(dirichlet_try_cnt + 1):
        # Each entry stores NumPy arrays assigned to that client.
        client_parts = [[] for _ in range(num_clients)]
        current_sizes = np.zeros(num_clients, dtype=np.int64)

        for class_nodes in class_indices:
            # Shuffle a copy so the cached class indices are unchanged.
            shuffled_nodes = class_nodes.copy()
            np.random.shuffle(shuffled_nodes)

            proportions = np.random.dirichlet(
                np.full(num_clients, alpha, dtype=np.float64)
            )

            # Preserve the balancing rule from the original implementation:
            # stop assigning to clients that have reached the average size.
            available_clients = current_sizes < average_client_size
            proportions *= available_clients

            proportion_sum = proportions.sum()

            if proportion_sum <= 0:
                # Defensive fallback. Normally this should not happen.
                available_ids = np.flatnonzero(available_clients)

                if available_ids.size == 0:
                    proportions = np.full(
                        num_clients,
                        1.0 / num_clients,
                    )
                else:
                    proportions = np.zeros(
                        num_clients,
                        dtype=np.float64,
                    )
                    proportions[available_ids] = (
                        1.0 / available_ids.size
                    )
            else:
                proportions /= proportion_sum

            split_points = (
                np.cumsum(proportions) * shuffled_nodes.size
            ).astype(np.int64)[:-1]

            partitions = np.split(
                shuffled_nodes,
                split_points,
            )

            for client_id, partition in enumerate(partitions):
                if partition.size == 0:
                    continue

                client_parts[client_id].append(partition)
                current_sizes[client_id] += partition.size

        minimum_size = int(current_sizes.min())

        if minimum_size >= least_samples:
            # Convert to sorted Python lists to match the original output.
            client_indices = []

            for parts in client_parts:
                if parts:
                    nodes = np.concatenate(parts)
                    nodes.sort()
                    client_indices.append(nodes.tolist())
                else:
                    client_indices.append([])

            client_sizes = current_sizes

            print(
                f"Dirichlet split succeeded after "
                f"{attempt + 1} attempt(s)."
            )
            break

    if client_indices is None:
        raise RuntimeError(
            f"No valid Dirichlet partition found for alpha={alpha} "
            f"after {dirichlet_try_cnt + 1} attempts. "
            f"Try increasing alpha, reducing least_samples, or "
            f"increasing dirichlet_try_cnt."
        )

    print(
        f"client sizes: min={client_sizes.min()}, "
        f"max={client_sizes.max()}, "
        f"mean={client_sizes.mean():.2f}"
    )

    # Compute the distribution without constructing client subgraphs
    # or looping over every client label individually.
    client_class_counts = np.zeros(
        (num_clients, num_classes),
        dtype=np.int64,
    )

    for client_id, nodes in enumerate(client_indices):
        if not nodes:
            continue

        node_array = np.asarray(nodes, dtype=np.int64)

        client_class_counts[client_id] = np.bincount(
            encoded_labels[node_array],
            minlength=num_classes,
        )

    # Stacked class-distribution plot.
    client_ids = np.arange(num_clients)
    bottom = np.zeros(num_clients, dtype=np.int64)

    for class_id, original_label in enumerate(unique_labels):
        counts = client_class_counts[:, class_id]

        plt.bar(
            client_ids,
            counts,
            bottom=bottom,
            label=str(original_label),
        )

        bottom += counts

    plt.xlabel("client_id")
    plt.ylabel("num_samples")
    plt.title(f"Dirichlet partition, alpha={alpha}")
    plt.legend(
        title="class",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )
    plt.tight_layout()
    plt.show()

    return client_indices


    

    




