import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv,GATConv,SAGEConv,GCN2Conv
import numpy as np
from nns.layers import BiGCNConv
from nns.function import BinActive


class GCNNet(torch.nn.Module):
    def __init__(self, num_feature, num_label, hidden_channels,dropout=0.0,add_self_loops=True):
        super(GCNNet,self).__init__()
        #self.input_dropout=torch.nn.Dropout(p=0.5)
        self.GCN1 = GCNConv(num_feature,hidden_channels,add_self_loops=add_self_loops)
        self.GCN2 = GCNConv(hidden_channels, num_label, add_self_loops=add_self_loops)  
        self.dropout = torch.nn.Dropout(p=dropout)
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        #x=self.input_dropout(x)
        x = self.GCN1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.GCN2(x, edge_index)
        
        return F.log_softmax(x, dim=1)
    
    def forward_2(self, data):
        x, edge_index = data.x, data.edge_index
        #x=self.input_dropout(x)
        x = self.GCN1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.GCN2(x, edge_index)
        
        return F.sigmoid(x)

    
class GATNet(torch.nn.Module):
    def __init__(self, num_feature, num_label, hidden_channels,dropout=0.0,add_self_loops=True):
        super(GATNet,self).__init__()
        self.GAT1 = GATConv(num_feature, hidden_channels, heads = 8, concat = True, dropout = dropout,add_self_loops=add_self_loops)
        self.GAT2 = GATConv(hidden_channels*8, num_label, dropout = dropout,add_self_loops=add_self_loops)  
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        x = self.GAT1(x, edge_index)
        x = F.relu(x)
        x = self.GAT2(x, edge_index)
        
        return F.log_softmax(x, dim=1)
    
class GGNet(torch.nn.Module):
    def __init__(self, num_feature, num_label, hidden_channels,dropout=0.0,add_self_loops=True):
        super(GGNet,self).__init__()
        self.GCN1 = GCNConv(num_feature, hidden_channels,add_self_loops=add_self_loops)
#         self.GAT1 = GATConv(256, 8, heads = 8, concat = True, dropout = 0.6)
        self.GAT2 = GATConv(hidden_channels, num_label, dropout = dropout,add_self_loops=add_self_loops)  
        self.dropout = torch.nn.Dropout(p=dropout)
        
    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        x = self.GCN1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
#         x = self.GAT1(x, edge_index)
#         x = F.relu(x)
        x = self.GAT2(x, edge_index)
        
        return F.log_softmax(x, dim=1)

class SAGENet(torch.nn.Module):
    def __init__(self, num_feature, num_label, hidden_channels,dropout=0.0,add_self_loops=True):
        super(SAGENet,self).__init__()
        self.GNN1 = SAGEConv(num_feature,hidden_channels,normalize=True,root_weight=add_self_loops)
        self.GNN2 = SAGEConv(hidden_channels,num_label,normalize=True,root_weight=add_self_loops)
#       
        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        
        x = self.GNN1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
#         x = self.GAT1(x, edge_index)
#         x = F.relu(x)
        x = self.GNN2(x, edge_index)
        
        return F.log_softmax(x, dim=1)

class GCN2Net(torch.nn.Module):
    def __init__(self, num_feature, num_label, hidden_channels, num_layers, alpha, theta,
                dropout=0.0,add_self_loops=True):
        super(GCN2Net, self).__init__()

        self.lins = torch.nn.ModuleList()
        self.lins.append(nn.Linear(num_feature, hidden_channels))
        self.lins.append(nn.Linear(hidden_channels, num_label))

        self.convs = torch.nn.ModuleList()
        for layer in range(num_layers):
            self.convs.append(
                GCN2Conv(hidden_channels, alpha, theta, layer + 1,
                        normalize=True,add_self_loops=add_self_loops))

        self.dropout = torch.nn.Dropout(p=dropout)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        #x = self.dropout(x)
        x = x_0 = self.lins[0](x).relu()

        for conv in self.convs:
            x = self.dropout(x)
            x = conv(x, x_0, edge_index)
            x = x.relu()

        x = self.dropout(x)
        x = self.lins[1](x)

        return x.log_softmax(dim=1)
    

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

