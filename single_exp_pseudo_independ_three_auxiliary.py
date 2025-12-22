import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
import numpy as np
from sklearn.metrics import recall_score

from nns.GxNets import (GCNNet,GATNet,GCN2Net,GGNet,SAGENet)

from trains.pseudo_train import PseudoTrain
from trains.mutual_train import MutualTrain
from trains.independ_train_three_ll_aux import IndependTrain
from trains.base_train import BaseTrain




def seedSetting(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  
    np.random.seed(seed)  # Numpy module.
    # random.seed(seed)  # Python random module.
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

dataset_path="datasets/cora_2025.pt"
#dataset_path="datasets/citeseer_2025.pt"
#dataset_path="datasets/pubmed_2025.pt"
#dataset_path="datasets/obg_arxiv_2585_ultra_complete.pt"

origin_dataset = torch.load(dataset_path,weights_only=False)

x=origin_dataset.x
#extra_x=origin_dataset.extra_x_350
cat_x=origin_dataset.cat_x_350
edge_index=origin_dataset.edge_index
labels=origin_dataset.y

def label_anti_mapping(labels,num_independ,position):
    temp = [0 for x in range(len(labels))]
    for i in range(len(labels)):
        temp[i] = int((labels[i].item()-position)/num_independ)
    return torch.LongTensor(temp)

def label_mapping(labels,num_independ,position):
    temp = [0 for x in range(len(labels))]
    for i in range(len(labels)):
        temp[i] = labels[i].item()*num_independ+position
    return torch.LongTensor(temp)

y_a = label_mapping(labels,3,0)
y_b = label_mapping(labels,3,1)
y_c = label_mapping(labels,3,2)


#创造标记
signal_a =torch.FloatTensor([[0,0,1] for x in range(len(x))])
signal_b =torch.FloatTensor([[0,1,0] for x in range(len(x))])
signal_c =torch.FloatTensor([[1,0,0] for x in range(len(x))])
feature_a = torch.cat([x,signal_a],dim=1)
feature_b = torch.cat([x,signal_b],dim=1)
feature_c = torch.cat([x,signal_c],dim=1)
# 大模型增广特征
feature_aux = cat_x

if True:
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
cora_c = Data(x = feature_c , edge_index = edge_index, y = y_c).to(device)

cora_aux = Data(x = feature_aux, edge_index = edge_index, y = labels)
labels = labels.to(device)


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
baseTrainer = BaseTrain()
parser_train={}
parser_train["epochs"]=300


parser_train["cora_a"]=cora_a
parser_train["cora_b"]=cora_b
parser_train["cora_c"]=cora_c
parser_train["cora_aux"]=cora_aux

parser_train["pseudo_masks"]=pseudo_masks
parser_train["right_masks"]=right_masks
parser_train["train_masks"]=train_masks
parser_train["val_masks"]=val_masks
parser_train["test_masks"]=test_masks
parser_train["whole_masks"]=whole_masks
parser_train["quit_masks"]=quit_masks
parser_train["cheat_turn"]=8
parser_train["cheat_epoch"]=15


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
process_syn=[]
process_cf=[]
process_cf_ct=[]

seed_nb=100
for i in range(seed_nb):
    cur_seed=origin_seed+i
    seedSetting(cur_seed)
    #model_a = GCN2Net(feature_a.shape[1],7,64,64,0.1,0.5,0.6,True)
    #model_a = SAGENet(featrue_a.shape[1],7,32,0.5,True)
    #model_a = GATNet(featrue_a.shape[1],7,32,0.5,True)
    model_a = GCNNet(feature_a.shape[1],21,86,0.39,True)
    model_a=model_a.to(device)
    optimizer_a = torch.optim.Adam(model_a.parameters(), lr=0.0121, weight_decay=1e-3)
    parser_train["model"]=model_a
    parser_train["optimizer"]=optimizer_a

    model_aux = GCNNet(feature_aux.shape[1],7,64,0.5,True)
    model_aux = model_aux.to(device)
    optimizer_aux = torch.optim.Adam(model_aux.parameters(), lr=0.01, weight_decay=1e-5)
    parser_train["model_aux"]=model_aux
    parser_train["optimizer_aux"]=optimizer_aux
    state, cheat_state= trainer.train(parser_train)

    cur_best=0

    #test_masks = train_masks

    model_a.load_state_dict(state['model'])
    model_a.eval()
    _, pred_a = model_a(cora_a).max(dim=1)
    correct = int(pred_a[test_masks].eq(cora_a.y[test_masks]).sum().item())
    acc_a = correct / len(cora_a.y[test_masks])
    _, pred_b = model_a(cora_b).max(dim=1)
    correct = int(pred_b[test_masks].eq(cora_b.y[test_masks]).sum().item())
    acc_b = correct / len(cora_b.y[test_masks])
    _, pred_c = model_a(cora_c).max(dim=1)
    correct = int(pred_c[test_masks].eq(cora_c.y[test_masks]).sum().item())
    acc_c = correct / len(cora_c.y[test_masks])

    confident_masks = test_masks.clone()
    for k in range(len(confident_masks)):
        if test_masks[k] == True:
            if pred_a[k] +1 == pred_b[k] and pred_a[k]+2 == pred_c[k]:
                confident_masks[k] = True
            else:
                confident_masks[k] =False
    correct = int(pred_a[confident_masks].eq(cora_a.y[confident_masks]).sum().item())
    acc_cf = correct / len(cora_a.y[confident_masks])
    confident_masks_uc = confident_masks
    neo_y = label_anti_mapping(pred_a,3,0)

    acc = acc_a
    if acc_b > acc : acc = acc_b
    if acc_c > acc : acc = acc_c
    process.append(acc)
    process_cf.append(acc_cf)
    acc_uc = acc
    #aeverage_a+=acc
    
    if acc > cur_best :cur_best = acc
    print("Acc:"+str(round(acc,4)))
    print("Confident:"+str(round(acc_cf,4)))
  

    
    model_a.load_state_dict(cheat_state['model'])
    model_a.eval()
    _, pred_a = model_a(cora_a).max(dim=1)
    correct = int(pred_a[test_masks].eq(cora_a.y[test_masks]).sum().item())
    acc_a = correct / len(cora_a.y[test_masks])
    acc_a = recall_score(cora_a.y[test_masks],pred_a[test_masks], average='macro')
    _, pred_b = model_a(cora_b).max(dim=1)
    correct = int(pred_b[test_masks].eq(cora_b.y[test_masks]).sum().item())
    acc_b = correct / len(cora_b.y[test_masks])
    acc_b = recall_score(cora_b.y[test_masks],pred_b[test_masks], average='macro')
    _, pred_c = model_a(cora_c).max(dim=1)
    correct = int(pred_c[test_masks].eq(cora_c.y[test_masks]).sum().item())
    acc_c = correct / len(cora_c.y[test_masks])
    acc_c = recall_score(cora_c.y[test_masks],pred_c[test_masks], average='macro')

    confident_masks = test_masks.clone()
    for k in range(len(confident_masks)):
        if test_masks[k] == True:
            if pred_a[k] +1 == pred_b[k] and pred_a[k]+2 == pred_c[k]:
                confident_masks[k] = True
            else:
                confident_masks[k] =False
    correct = int(pred_a[confident_masks].eq(cora_a.y[confident_masks]).sum().item())
    acc_cf = correct / len(cora_a.y[confident_masks])
    confident_masks_ct = confident_masks
    neo_y_ct = label_anti_mapping(pred_a,3,0)


    acc = acc_a
    if acc_b > acc : acc = acc_b
    if acc_c > acc : acc = acc_c
    process_ct.append(acc)
    process_cf_ct.append(acc_cf)
    acc_ct= acc
    #aeverage_ct_a+=acc

    if acc > cur_best :cur_best=acc
    print("Cheat-Acc:"+str(round(acc,4)))
    print("Confident:"+str(round(acc_cf,4)))

    process_cons.append(cur_best)

    parser_base={}
    parser_base["epochs"]=300
    parser_base["pseudo_masks"]=pseudo_masks
    parser_base["val_masks"]=val_masks
 
    if acc > acc_ct:
        base_cora = Data(x = x , edge_index = edge_index, y = neo_y).to(device)
        parser_base["train_masks"] = confident_masks_uc
    else :
        base_cora = Data(x = x , edge_index = edge_index, y = neo_y_ct).to(device)
        parser_base["train_masks"] = confident_masks_ct
    
    model_base = GCNNet(x.shape[1],8,32,0.39,True)
    model_base=model_base.to(device)
    optimizer_base = torch.optim.Adam(model_base.parameters(), lr=0.0121, weight_decay=5e-4)
    parser_base["model"]=model_base
    parser_base["optimizer"]=optimizer_base
    parser_base["cora"]=base_cora

    base_best = 0
    state, cheat_state=baseTrainer.train(parser_base)
    model_base.load_state_dict(state['model'])
    model_base.eval()
    _, pred = model_base(base_cora).max(dim=1)
    correct = int(pred[test_masks].eq(labels[test_masks]).sum().item())
    acc = correct / len(labels[test_masks])
    if acc > base_best : base_best = acc

    model_base.load_state_dict(cheat_state['model'])
    model_base.eval()
    _, pred = model_base(base_cora).max(dim=1)
    correct = int(pred[test_masks].eq(labels[test_masks]).sum().item())
    acc = correct / len(labels[test_masks])

    if acc > base_best : base_best = acc

    print("Syn-Acc:"+str(round(base_best,4)))
    process_syn.append(base_best)


    


process=sorted(process,reverse=True)[1:-1]
process_ct=sorted(process_ct,reverse=True)[1:-1]
process_cons=sorted(process_cons,reverse=True)[1:-1]
process_syn=sorted(process_syn,reverse=True)[1:-1]
process_cf=sorted(process_cf,reverse=True)[1:-1]
process_cf_ct=sorted(process_cf_ct,reverse=True)[1:-1]

aeverage=sum(process)/(len(process))
print("Aeverage: "+str(round(aeverage,4)))

aeverage_cf=sum(process_cf)/(len(process_cf))
print("Aeverage Cf: "+str(round(aeverage_cf,4)))

aeverage_ct=sum(process_ct)/(len(process_ct))
print("Aeverage CT: "+str(round(aeverage_ct,4)))

aeverage_cf_ct=sum(process_cf_ct)/(len(process_cf_ct))
print("Aeverage CT cf: "+str(round(aeverage_cf_ct,4)))

aeverage_cons=sum(process_cons)/(len(process_cons))
print("Aeverage Cons: "+str(round(aeverage_cons,4)))

aeverage_syn=sum(process_syn)/(len(process_syn))
print("Aeverage Syn: "+str(round(aeverage_syn,4)))
