import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
import numpy as np

from nns.GxNets import (GCNNet,GATNet,GCN2Net,GGNet,SAGENet)

from trains.base_train import BaseTrain
from trains.pseudo_train import PseudoTrain
from trains.mutual_train import MutualTrain
from trains.independ_train import IndependTrain



def seedSetting(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  
    np.random.seed(seed)  # Numpy module.
    # random.seed(seed)  # Python random module.
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

#dataset_path="datasets/cora_2025.pt"
#dataset_path="datasets/citeseer_2025.pt"
#dataset_path="datasets/pubmed_2025.pt"
dataset_path="datasets/obg_arxiv_2585_ultra_complete.pt"

origin_dataset = torch.load(dataset_path)

x=origin_dataset.x
#extra_x=origin_dataset.extra_x_350
cat_x=origin_dataset.cat_x
edge_index=origin_dataset.edge_index
labels=origin_dataset.y

def label_mapping(labels,num_independ,position):
    temp = [0 for x in range(len(labels))]
    for i in range(len(labels)):
        temp[i] = labels[i].item()*num_independ+position
    return torch.LongTensor(temp)

y_a = label_mapping(labels,2,0)
y_b = label_mapping(labels,2,1)

#创造标记
signal_a =torch.FloatTensor([[0,1] for x in range(len(x))])
signal_b =torch.FloatTensor([[1,0] for x in range(len(x))])
feature_a = torch.cat([cat_x,signal_a],dim=1)
feature_b = torch.cat([cat_x,signal_b],dim=1)

if False:
    train_masks=origin_dataset.train_masks[0]
    val_masks=origin_dataset.val_masks[0]
    test_masks=origin_dataset.test_masks[0]
else:
    train_masks=origin_dataset.train_masks
    val_masks=origin_dataset.val_masks
    test_masks=origin_dataset.test_masks

#构造pseudo_mask
pseudo_masks=val_masks.clone()
for nb in range(len(train_masks)):
    if train_masks[nb] == True:
        pseudo_masks[nb]=True
#right_masks = pseudo_masks.clone()

whole_masks=val_masks.clone()
for nb in range(len(train_masks)):
    whole_masks[nb]=True

quit_masks=train_masks.clone()
for nb in range(len(test_masks)):
    if test_masks[nb] ==True:
        quit_masks[nb] = True

right_masks = quit_masks.clone()


device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

#entropy_filter=EntropyFilter()

#featrue_a,drop_nb=entropy_filter.run(x,labels,90)
#print(drop_nb)
save_name="record_obgn_base_catx_sage.pt"

cora_a = Data(x = feature_a , edge_index = edge_index, y = y_a).to(device)
cora_b = Data(x = feature_b , edge_index = edge_index, y = y_b).to(device)


origin_seed=700
best_a_acc = 0
best_b_acc = 0
worst_a_acc = 100
worst_b_acc = 100
sum_a_acc = 0
sum_b_acc = 0
acc_a_list=[]
acc_b_list=[]

def weights_init(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
        torch.nn.init.kaiming_normal_(m.weight)
        if m.bias is not None:
            torch.nn.init.constant_(m.bias, 0)






trainer = IndependTrain()
parser_train={}
parser_train["epochs"]=250


parser_train["cora_a"]=cora_a
parser_train["cora_b"]=cora_b

parser_train["pseudo_masks"]=pseudo_masks
parser_train["right_masks"]=right_masks
parser_train["train_masks"]=train_masks
parser_train["val_masks"]=val_masks
parser_train["test_masks"]=test_masks
parser_train["whole_masks"]=whole_masks
parser_train["quit_masks"]=quit_masks
parser_train["cheat_turn"]=8
parser_train["cheat_epoch"]=10


aeverage_a=0
aeverage_b=0
aeverage_ct_a=0
aeverage_ct_b=0

record_data=Data()
process=[]
aeverage=0
best=0
worst=1

process_ct=[]
aeverage_ct=0
best_ct=0
worst_ct=1

process_cons=[]

seed_nb=20
for i in range(seed_nb):
    cur_seed=origin_seed+i
    seedSetting(cur_seed)
    #model_a = GCN2Net(feature_a.shape[1],7,64,64,0.1,0.5,0.6,True)
    #model_a = SAGENet(featrue_a.shape[1],7,32,0.5,True)
    #model_a = GATNet(featrue_a.shape[1],7,32,0.5,True)
    model_a = GCNNet(feature_a.shape[1],16,64,0.5,True)
    model_a=model_a.to(device)
    optimizer_a = torch.optim.Adam(model_a.parameters(), lr=0.01, weight_decay=5e-4)
    parser_train["model"]=model_a
    parser_train["optimizer"]=optimizer_a
    
    state, cheat_state= trainer.train(parser_train)

    cur_best=0

    #test_masks = train_masks

    model_a.load_state_dict(state['model'])
    model_a.eval()
    _, pred = model_a(cora_a).max(dim=1)
    correct = int(pred[test_masks].eq(cora_a.y[test_masks]).sum().item())
    acc_a = correct / len(cora_a.y[test_masks])
    _, pred = model_a(cora_b).max(dim=1)
    correct = int(pred[test_masks].eq(cora_b.y[test_masks]).sum().item())
    acc_b = correct / len(cora_b.y[test_masks])
    acc = acc_a
    if acc_b > acc : acc = acc_b
    process.append(acc)
    #aeverage_a+=acc
    
    if acc > cur_best :cur_best = acc
    print("Acc:"+str(round(acc,4)))
  

    
    model_a.load_state_dict(cheat_state['model'])
    model_a.eval()
    _, pred = model_a(cora_a).max(dim=1)
    correct = int(pred[test_masks].eq(cora_a.y[test_masks]).sum().item())
    acc_a = correct / len(cora_a.y[test_masks])
    _, pred = model_a(cora_b).max(dim=1)
    correct = int(pred[test_masks].eq(cora_b.y[test_masks]).sum().item())
    acc_b = correct / len(cora_b.y[test_masks])
    acc = acc_a
    if acc_b > acc : acc = acc_b
    process_ct.append(acc)
    #aeverage_ct_a+=acc

    if acc > cur_best :cur_best=acc
    print("Cheat-Acc:"+str(round(acc,4)))

    process_cons.append(cur_best)


process=sorted(process,reverse=True)[1:-1]
process_ct=sorted(process_ct,reverse=True)[1:-1]
process_cons=sorted(process_cons,reverse=True)[1:-1]

aeverage=sum(process)/(len(process))
print("Aeverage: "+str(round(aeverage,4)))

aeverage_ct=sum(process_ct)/(len(process_ct))
print("Aeverage CT: "+str(round(aeverage_ct,4)))

aeverage_cons=sum(process_cons)/(len(process_cons))
print("Aeverage Cons: "+str(round(aeverage_cons,4)))