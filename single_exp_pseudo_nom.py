import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
import numpy as np

from nns.GxNets import (GCNNet,GATNet,GCN2Net,GGNet,SAGENet)


from trains.pseudo_train import PseudoTrain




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
dataset_path="datasets/obg_arxiv_2585_ultra_complete.pt"

origin_dataset = torch.load(dataset_path)

x=origin_dataset.x
extra_x=origin_dataset.extra_x
cat_x=origin_dataset.cat_x
edge_index=origin_dataset.edge_index
labels=origin_dataset.y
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
feature_a = cat_x
#featrue_a,drop_nb=entropy_filter.run(x,labels,90)
#print(drop_nb)
save_name="record_obgn_base_catx_sage.pt"
cora_a = Data(x = feature_a , edge_index = edge_index, y = labels).to(device)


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






trainer = PseudoTrain()
parser_train={}
parser_train["epochs"]=200


parser_train["cora"]=cora_a

parser_train["pseudo_masks"]=pseudo_masks
parser_train["right_masks"]=right_masks
parser_train["train_masks"]=train_masks
parser_train["val_masks"]=val_masks
parser_train["test_masks"]=test_masks
parser_train["whole_masks"]=whole_masks
parser_train["quit_masks"]=quit_masks
parser_train["cheat_turn"]=3
parser_train["cheat_epoch"]=50

record_data=Data()
process=[]
aeverage=0
best=0
worst=1

process_ct=[]
aeverage_ct=0
best_ct=0
worst_ct=1

aeverage_val=0

aeverage_sel=0

seed_nb=10
for i in range(seed_nb):
    cur_seed=origin_seed+i
    seedSetting(cur_seed)
    #model_a = GCN2Net(feature_a.shape[1],7,64,64,0.1,0.5,0.6,True)
    #model_a = SAGENet(featrue_a.shape[1],7,32,0.5,True)
    #model_a = GATNet(featrue_a.shape[1],7,32,0.5,True)
    model_a = GCNNet(feature_a.shape[1],8,32,0.5,True)
    model_a=model_a.to(device)
    optimizer_a = torch.optim.Adam(model_a.parameters(), lr=0.01, weight_decay=5e-4)
    parser_train["model"]=model_a

    parser_train["optimizer"]=optimizer_a
    
    state_a, cheat_state = trainer.train(parser_train)

    cur_best=0

    model_a.load_state_dict(state_a['model'])
    model_a.eval()
    _, pred = model_a(cora_a).max(dim=1)
    correct = int(pred[test_masks].eq(cora_a.y[test_masks]).sum().item())
    acc = correct / len(cora_a.y[test_masks])
    process.append(round(acc,4))
    aeverage+=acc
    if acc > best:best=acc
    if acc < worst:worst=acc

    print("Acc:"+str(round(acc,4)))
    if acc > cur_best :cur_best=acc

    
    model_a.load_state_dict(cheat_state['model'])
    model_a.eval()
    _, pred = model_a(cora_a).max(dim=1)
    correct = int(pred[test_masks].eq(cora_a.y[test_masks]).sum().item())
    acc = correct / len(cora_a.y[test_masks])
    process_ct.append(round(acc,4))
    aeverage_ct+=acc
    if acc > best_ct:best_ct=acc
    if acc < worst_ct:worst_ct=acc

    print("Cheat-Acc:"+str(round(acc,4)))
    if acc > cur_best :cur_best=acc


    aeverage_sel+=cur_best

aeverage=round(aeverage/seed_nb*1.0,4)
best=round(best,4)
worst=round(worst,4)
print("Aeverage:"+str(aeverage))
#print("Best:"+str(best))
#print("Worst:"+str(worst))
record_data.process=process
record_data.aeverage=aeverage
record_data.best=best
record_data.worst=worst


aeverage_ct=round(aeverage_ct/seed_nb*1.0,4)
best_ct=round(best_ct,4)
worst_ct=round(worst_ct,4)
record_data.process_ct=process_ct
record_data.aeverage_ct=aeverage_ct
record_data.best_ct=best_ct
record_data.worst_ct=worst_ct
print("Aeverage CT:"+str(aeverage_ct))
#print("Best CT:"+str(best_ct))
#print("Worst CT:"+str(worst_ct))

aeverage_sel=round(aeverage_sel/seed_nb*1.0,4)
print("Aeverage SEL:"+str(aeverage_sel))

#torch.save(record_data,save_name)
