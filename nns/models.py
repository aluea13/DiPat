import torch
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops

from layers import BiGCNConv
from function import BinActive, BinLinear


class BiGCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, layers, dropout, print_log=True):
        super(BiGCN, self).__init__()

        if print_log:
            print("Create a {:d}-layered Bi-GCN.".format(layers))

        self.layers = layers
        self.dropout = dropout
        self.bn1 = torch.nn.BatchNorm1d(in_channels, affine=False)

        convs = []
        for i in range(self.layers):
            in_dim = hidden_channels if i > 0 else in_channels
            out_dim = hidden_channels if i < self.layers - 1 else out_channels
            if print_log:
                print("Layer {:d}, in_dim {:d}, out_dim {:d}".format(i, in_dim, out_dim))
            convs.append(BiGCNConv(in_dim, out_dim, cached=True, bi=True))
        self.convs = torch.nn.ModuleList(convs)

        self.reset_parameters()

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = self.bn1(x)

        for i, conv in enumerate(self.convs):
            x = BinActive()(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)

        return F.log_softmax(x, dim=1)


