import torch
import torch.nn.functional as F
import copy
class MutualTrain :
    def __init__(self):
        pass

    def train(self,parser_dict):
        epochs= parser_dict["epochs"]
        model_a=parser_dict["model_a"]
        model_b=parser_dict["model_b"]
        optimizer_a=parser_dict["optimizer_a"]
        optimizer_b=parser_dict["optimizer_b"]
        cora=parser_dict["cora"]
        train_masks=parser_dict["train_masks"]
        #test_masks=parser_dict["test_masks"]
        val_masks = parser_dict["val_masks"]
        pseudo_masks = parser_dict["pseudo_masks"]
        test_masks = parser_dict["test_masks"]
        whole_masks=parser_dict["whole_masks"]
        quit_masks=parser_dict["quit_masks"]
        right_masks=parser_dict["right_masks"]
        cheat_turn = parser_dict["cheat_turn"]
        cheat_epoch = parser_dict["cheat_epoch"]

        #val_masks= test_masks

        cheat_best_a=0
        cheat_state_a=None
        cheat_best_b=0
        cheat_state_b=None
        val_state=None

        #预训练a
        for epoch in range(epochs):
            optimizer_a.zero_grad()
            out = model_a(cora)
            loss = F.nll_loss(out[train_masks], cora.y[train_masks])
            loss.backward()
            optimizer_a.step()
    
            
            if((epoch + 1)% 1 == 0):
                model_a.eval()
                _, pred = model_a(cora).max(dim=1)
                cheat_correct=int(pred[val_masks].eq(cora.y[val_masks]).sum().item())
                cheat_acc = cheat_correct / len(cora.y[val_masks])
                if cheat_acc > cheat_best_a:
                    cheat_best_a=cheat_acc
                    cheat_state_a = dict([('model',copy.deepcopy(model_a.state_dict())),
                                     ('optim',copy.deepcopy(optimizer_a.state_dict()))])
                model_a.train()
        # state = dict([('model',copy.deepcopy(model.state_dict())),
        #                                 ('optim',copy.deepcopy(optimizer.state_dict()))])
        #预训练b
        for epoch in range(epochs):
            optimizer_b.zero_grad()
            out = model_b(cora)
            loss = F.nll_loss(out[train_masks], cora.y[train_masks])
            loss.backward()
            optimizer_b.step()
    
            
            if((epoch + 1)% 1 == 0):
                model_b.eval()
                _, pred = model_b(cora).max(dim=1)
                cheat_correct=int(pred[val_masks].eq(cora.y[val_masks]).sum().item())
                cheat_acc = cheat_correct / len(cora.y[val_masks])
                if cheat_acc > cheat_best_b:
                    cheat_best_b=cheat_acc
                    cheat_state_b = dict([('model',copy.deepcopy(model_a.state_dict())),
                                     ('optim',copy.deepcopy(optimizer_a.state_dict()))])
                model_a.train()
        #伪标签迭代

        
        for i in range(cheat_turn):
            #获得伪标签
            model_a.load_state_dict(cheat_state_a["model"])
            model_a.eval()
            _, cur_labels_a = model_a(cora).max(dim=1)

            model_b.load_state_dict(cheat_state_b["model"])
            model_b.eval()
            _, cur_labels_b = model_b(cora).max(dim=1)

            #教师强制训练集
            for i in range(len(train_masks)):
                if train_masks[i] == True:
                    cur_labels_a[i]=cora.y[i]
                    cur_labels_b[i]=cora.y[i]
            model_a.train()
            model_b.train()
            #只学相同的
            for i in range(len(whole_masks)):
                if whole_masks[i] == True:
                    if cur_labels_a[i] == cur_labels_b[i]:
                        right_masks[i]= True
                    else:
                        right_masks[i] = False

            for epoch in range(cheat_epoch):
                optimizer_a.zero_grad()
                out = model_a(cora)
                loss = F.nll_loss(out[right_masks], cur_labels_a[right_masks])
                loss.backward()
                optimizer_a.step()
                if((epoch + 1)% 1 == 0):
                    model_a.eval()
                    _, pred = model_a(cora).max(dim=1)
                    cheat_correct=int(pred[val_masks].eq(cora.y[val_masks]).sum().item())
                    cheat_acc = cheat_correct / len(cora.y[val_masks])
                    if cheat_acc > cheat_best_a:
                        cheat_best_a=cheat_acc
                        cheat_state_a = dict([('model',copy.deepcopy(model_a.state_dict())),
                                        ('optim',copy.deepcopy(optimizer_a.state_dict()))])
                    model_a.train()
            
            for epoch in range(cheat_epoch):
                optimizer_b.zero_grad()
                out = model_b(cora)
                loss = F.nll_loss(out[right_masks], cur_labels_b[right_masks])
                loss.backward()
                optimizer_b.step()
                if((epoch + 1)% 1 == 0):
                    model_b.eval()
                    _, pred = model_b(cora).max(dim=1)
                    cheat_correct=int(pred[val_masks].eq(cora.y[val_masks]).sum().item())
                    cheat_acc = cheat_correct / len(cora.y[val_masks])
                    if cheat_acc > cheat_best_b:
                        cheat_best_b=cheat_acc
                        cheat_state_b = dict([('model',copy.deepcopy(model_b.state_dict())),
                                        ('optim',copy.deepcopy(optimizer_b.state_dict()))])
                    model_b.train()


        state_a = dict([('model',copy.deepcopy(model_a.state_dict())),
                                         ('optim',copy.deepcopy(optimizer_a.state_dict()))])
        state_b = dict([('model',copy.deepcopy(model_b.state_dict())),
                                         ('optim',copy.deepcopy(optimizer_b.state_dict()))])
        return state_a,cheat_state_a,state_b,cheat_state_b

