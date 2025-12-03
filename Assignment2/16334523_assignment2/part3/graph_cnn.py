import torch.nn as nn
import torch

import torch.nn.functional as F
from torch_geometric.utils import add_self_loops


class MatrixGraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super(MatrixGraphConvolution, self).__init__()
        self.W = nn.Parameter(torch.Tensor(out_features, in_features))
        self.B = nn.Parameter(torch.Tensor(out_features, in_features))

        nn.init.xavier_uniform_(self.W)
        nn.init.zeros_(self.B)

    def make_adjacency_matrix(self, edge_index, num_nodes):
        """
        Creates adjacency matrix from edge index.

        :param edge_index: [source, destination] pairs defining directed edges nodes. dims: [2, num_edges]
        :param num_nodes: number of nodes in the graph.
        :return: adjacency matrix with shape [num_nodes, num_nodes]

        Hint: A[i,j] -> there is an edge from node j to node i
        """

        adjacency_matrix = torch.zeros((num_nodes, num_nodes), device=edge_index.device)
        sources, destinations = edge_index
        adjacency_matrix[destinations, sources] = 1.0

        return adjacency_matrix

    def make_inverted_degree_matrix(self, edge_index, num_nodes):
        """
        Creates inverted degree matrix from edge index.

        :param edge_index: [source, destination] pairs defining directed edges nodes. shape: [2, num_edges]
        :param num_nodes: number of nodes in the graph.
        :return: inverted degree matrix with shape [num_nodes, num_nodes]. Set degree of nodes without an edge to 1.
        """

        degree_vector = torch.zeros(num_nodes, device=edge_index.device)
        _, destinations = edge_index
        ones = torch.ones(destinations.size(0), device=edge_index.device)
        degree_vector = degree_vector.index_add(0, destinations, ones)
        degree_vector[degree_vector == 0] = 1.0  # to avoid division by zero

        inverted_degree_vector = 1.0 / degree_vector

        inverted_degree_matrix = torch.diag(inverted_degree_vector)

        return inverted_degree_matrix

    def forward(self, x, edge_index):
        """
        Forward propagation for GCNs using efficient matrix multiplication.

        :param x: values of nodes. shape: [num_nodes, num_features]
        :param edge_index: [source, destination] pairs defining directed edges nodes. shape: [2, num_edges]
        :return: activations for the GCN
        """
        A = self.make_adjacency_matrix(edge_index, x.size(0))
        D_inv = self.make_inverted_degree_matrix(edge_index, x.size(0))
        out = D_inv @ A @ x @ self.W.T + x @ self.B.T
        return out

class MessageGraphConvolution(nn.Module):
    def __init__(self, in_features, out_features):
        super(MessageGraphConvolution, self).__init__()
        self.W = nn.Parameter(torch.Tensor(out_features, in_features))
        self.B = nn.Parameter(torch.Tensor(out_features, in_features))

        nn.init.xavier_uniform_(self.W)
        nn.init.zeros_(self.B)

    @staticmethod
    def message(x, edge_index):
        """
        message step of the message passing algorithm for GCNs.

        :param x: values of nodes. shape: [num_nodes, num_features]
        :param edge_index: [source, destination] pairs defining directed edges nodes. shape: [2, num_edges]
        :return: message vector with shape [num_nodes, num_in_features]. Messages correspond to the old node values.

        Hint: check out torch.Tensor.index_add function
        """
        sources, destinations = edge_index

        messages = x[sources]

        aggregated_messages = torch.zeros_like(x)
        aggregated_messages = aggregated_messages.index_add(0, destinations, messages)

        sum_weight = torch.zeros(x.size(0), device=x.device)
        ones = torch.ones(destinations.size(0), device=x.device)
        sum_weight = sum_weight.index_add(0, destinations, ones)
        sum_weight[sum_weight == 0] = 1.0  # to avoid division by zero

        aggregated_messages = aggregated_messages / sum_weight.unsqueeze(1)

        return aggregated_messages

    def update(self, x, messages):
        """
        update step of the message passing algorithm for GCNs.

        :param x: values of nodes. shape: [num_nodes, num_features]
        :param messages: messages vector with shape [num_nodes, num_in_features]
        :return: updated values of nodes. shape: [num_nodes, num_out_features]
        """
        
        x = messages @ self.W.T + x @ self.B.T

        return x

    def forward(self, x, edge_index):
        message = self.message(x, edge_index)
        x = self.update(x, message)
        return x


class GraphAttention(nn.Module):
    def __init__(self, in_features, out_features):
        super(GraphAttention, self).__init__()
        self.W = nn.Parameter(torch.Tensor(out_features, in_features))
        self.a = nn.Parameter(torch.Tensor(out_features * 2))

        nn.init.xavier_uniform_(self.W)
        nn.init.uniform_(self.a, 0, 1)

    def forward(self, x, edge_index, debug=False):
        """
        Forward propagation for GATs.
        Follow the implementation of Graph attention networks (Veličković et al. 2018).

        :param x: values of nodes. shape: [num_nodes, num_features]
        :param edge_index: [source, destination] pairs defining directed edges. shape: [2, num_edges]
        :param debug: used for tests
        :return: updated values of nodes. shape: [num_nodes, num_out_features]
        :return: debug data for tests:
                messages -> outgoing unweighted messages with shape [num_nodes + num_edges, num_out_features]
                edge_weights -> unnormalized edge weights, i.e. exp(e_ij)
                softmax_weights -> per-destination softmax normalizer
        """
        # ensure self-loops
        edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))

        sources, destinations = edge_index
        num_nodes = x.size(0)

        activations = x @ self.W.T              

        # Messages along edges: h_i for each edge i->j
        messages = activations[sources]            

        attention_inputs = torch.cat(
            [messages, activations[destinations]],
            dim=1                                   
        )

        e_ij = F.leaky_relu(
            (attention_inputs * self.a).sum(dim=1),
            negative_slope=0.2
        )                                          
        edge_weights_numerator = torch.exp(e_ij)   

        weighted_messages = messages * edge_weights_numerator.unsqueeze(1)  

        # Softmax denominator per destination node: sum_i exp(e_ij)
        softmax_denominator = torch.zeros(num_nodes, device=x.device)       
        softmax_denominator = softmax_denominator.index_add(
            0, destinations, edge_weights_numerator
        )
        softmax_denominator = torch.clamp(softmax_denominator, min=1e-16)

        # Aggregate weighted messages per destination node
        aggregated_messages = torch.zeros_like(activations)                
        aggregated_messages = aggregated_messages.index_add(
            0, destinations, weighted_messages
        )

        # Normalize by softmax denominator
        aggregated_messages = aggregated_messages / softmax_denominator.unsqueeze(1)

        if not debug:
            return aggregated_messages
        
        return aggregated_messages, {'edge_weights': edge_weights_numerator, 'softmax_weights': softmax_denominator,
                                     'messages': messages}

