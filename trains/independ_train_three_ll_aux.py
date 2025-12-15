import torch
import torch.nn.functional as F
import copy
import math
class IndependTrain :
    def __init__(self):
        pass

    def train(self,parser_dict):
        epochs= parser_dict["epochs"]
        model=parser_dict["model"]
        model_aux = parser_dict["model_aux"]
        optimizer=parser_dict["optimizer"]
        optimizer_aux=parser_dict["optimizer_aux"]
        cora_a=parser_dict["cora_a"]
        cora_b=parser_dict["cora_b"]
        cora_c=parser_dict["cora_c"]
        cora_aux=parser_dict["cora_aux"]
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

       
        val_state=None
        val_masks = pseudo_masks

        cheat_best_aux = 0
        cheat_state_aux = None
        #预训练aux
        for epoch in range(epochs):
            optimizer_aux.zero_grad()
            out = model_aux(cora_aux)
            loss = F.nll_loss(out[train_masks], cora_aux.y[train_masks])
            loss.backward()
            optimizer_aux.step()
            if((epoch + 1)% 1 == 0):
                model_aux.eval()
                _, pred = model_aux(cora_aux).max(dim=1)
                cheat_correct=int(pred[val_masks].eq(cora_aux.y[val_masks]).sum().item())
                cheat_acc= cheat_correct / len(cora_aux.y[val_masks])
                if cheat_acc > cheat_best_aux:
                    cheat_best_aux=cheat_acc
                    cheat_state_aux = dict([('model',copy.deepcopy(model_aux.state_dict())),
                                     ('optim',copy.deepcopy(optimizer_aux.state_dict()))])
                model_aux.train()

        cheat_best=0
        cheat_state=None
        #预训练a
        for epoch in range(epochs):
            optimizer.zero_grad()
            if epoch % 3 == 0 :
                out = model(cora_a)
                loss = F.nll_loss(out[train_masks], cora_a.y[train_masks])
            elif epoch % 3 == 1:
                out = model(cora_b)
                loss = F.nll_loss(out[train_masks], cora_b.y[train_masks])
            else:
                out = model(cora_c)
                loss = F.nll_loss(out[train_masks], cora_c.y[train_masks])
            loss.backward()
            optimizer.step()

            
            if((epoch + 1)% 1 == 0):
                model.eval()
                _, pred = model(cora_a).max(dim=1)
                cheat_correct=int(pred[val_masks].eq(cora_a.y[val_masks]).sum().item())
                cheat_acc_a = cheat_correct / len(cora_a.y[val_masks])

                _, pred = model(cora_b).max(dim=1)
                cheat_correct=int(pred[val_masks].eq(cora_b.y[val_masks]).sum().item())
                cheat_acc_b = cheat_correct / len(cora_b.y[val_masks])

                _, pred = model(cora_c).max(dim=1)
                cheat_correct=int(pred[val_masks].eq(cora_c.y[val_masks]).sum().item())
                cheat_acc_c = cheat_correct / len(cora_c.y[val_masks])

                cheat_acc = (cheat_acc_a+cheat_acc_b+cheat_acc_c)/3

                if cheat_acc > cheat_best:
                    cheat_best=cheat_acc
                    cheat_state = dict([('model',copy.deepcopy(model.state_dict())),
                                     ('optim',copy.deepcopy(optimizer.state_dict()))])
                model.train()
        # state = dict([('model',copy.deepcopy(model.state_dict())),
        #                                 ('optim',copy.deepcopy(optimizer.state_dict()))])
     
        #return state ,cheat_state
        #伪标签迭代

        
        for turn in range(cheat_turn):
            #获得伪标签
            model.load_state_dict(cheat_state["model"])
            model.eval()
            out_a = model(cora_a)
            out_b = model(cora_b)
            out_c = model(cora_c)
            _, cur_labels_a = out_a.max(dim=1)
            _, cur_labels_b = out_b.max(dim=1)
            _, cur_labels_c = out_c.max(dim=1)

            #获得辅助伪标签
            model_aux.load_state_dict(cheat_state_aux["model"])
            model_aux.eval()
            out_aux = model_aux(cora_aux)
            _, cur_labels_aux = out_aux.max(dim=1)



            #教师强制训练集
            for i in range(len(train_masks)):
                if train_masks[i] == True:
                    cur_labels_a[i]=cora_a.y[i]
                    cur_labels_b[i]=cora_b.y[i]
                    cur_labels_c[i]=cora_c.y[i]
                    cur_labels_aux[i]=cora_aux.y[i]
            
            #尽信书不如无书
            score_dict={}

            for i in range(len(whole_masks)):
                if cur_labels_a[i]+1 == cur_labels_b[i] and cur_labels_a[i]+2 == cur_labels_c[i]:
                    lowest=1
                    if out_a[i][cur_labels_a[i]].item()<lowest : lowest =out_a[i][cur_labels_a[i]].item()
                    if out_b[i][cur_labels_b[i]].item()<lowest : lowest =out_b[i][cur_labels_b[i]].item()
                    if out_c[i][cur_labels_c[i]].item()<lowest : lowest =out_c[i][cur_labels_c[i]].item()

                    temp = lowest
                    if cur_labels_aux[i]*3 == cur_labels_a[i]:
                        temp += 0.1*out_aux[i][cur_labels_aux[i]].item()
                    score_dict[i]=temp
            
            temp= sorted(score_dict.items(),key=lambda x:x[1],reverse=True)

            rank_dict={}
            for i,e in enumerate(temp):
                rank_dict[e[0]]=i
            
            limited_pt=math.ceil(len(whole_masks)*(0.45+0.045*turn))
            #limited_pt=math.ceil(len(whole_masks)*(0.88))

            model.train()
            #只学相同的
            for i in range(len(whole_masks)):
                if whole_masks[i] == True:
                    if cur_labels_a[i]+1 == cur_labels_b[i] and cur_labels_a[i]+2 == cur_labels_c[i]:
                        if rank_dict[i]<limited_pt or train_masks[i] == True:
                            right_masks[i] = True
                        else:
                            right_masks[i] = False
                    else:
                        right_masks[i] = False
            # 更新model
            for epoch in range(cheat_epoch):
                optimizer.zero_grad()
                if epoch % 3 == 0 :
                    out = model(cora_a)
                    loss = F.nll_loss(out[right_masks], cur_labels_a[right_masks])
                elif epoch % 3 == 1 :
                    out = model(cora_b)
                    loss = F.nll_loss(out[right_masks], cur_labels_b[right_masks])
                else :
                    out = model(cora_c)
                    loss = F.nll_loss(out[right_masks], cur_labels_c[right_masks])

                loss.backward()
                optimizer.step()
                if((epoch + 1)% 1 == 0):
                    model.eval()
                    _, pred = model(cora_a).max(dim=1)
                    cheat_correct=int(pred[val_masks].eq(cora_a.y[val_masks]).sum().item())
                    cheat_acc_a = cheat_correct / len(cora_a.y[val_masks])
                    _, pred = model(cora_b).max(dim=1)
                    cheat_correct=int(pred[val_masks].eq(cora_b.y[val_masks]).sum().item())
                    cheat_acc_b = cheat_correct / len(cora_b.y[val_masks])
                    _, pred = model(cora_c).max(dim=1)
                    cheat_correct=int(pred[val_masks].eq(cora_c.y[val_masks]).sum().item())
                    cheat_acc_c = cheat_correct / len(cora_c.y[val_masks])
                    cheat_acc = (cheat_acc_a+cheat_acc_b+cheat_acc_c)/3
                    
                    if cheat_acc > cheat_best:
                        cheat_best=cheat_acc
                        cheat_state = dict([('model',copy.deepcopy(model.state_dict())),
                                        ('optim',copy.deepcopy(optimizer.state_dict()))])
                    model.train()
            # 更新model_aux
            for i in range(len(whole_masks)):
                cur_labels_aux[i] = int(cur_labels_a[i]/3)
            for epoch in range(cheat_epoch):
                optimizer_aux.zero_grad()
                out = model_aux(cora_aux)
                loss = F.nll_loss(out[right_masks], cur_labels_aux[right_masks])
                loss.backward()
                optimizer_aux.step()
                if((epoch + 1)% 1 == 0):
                    model_aux.eval()
                    _, pred = model_aux(cora_aux).max(dim=1)
                    cheat_correct=int(pred[val_masks].eq(cora_aux.y[val_masks]).sum().item())
                    cheat_acc= cheat_correct / len(cora_aux.y[val_masks])
                    if cheat_acc > cheat_best_aux:
                        cheat_best_aux=cheat_acc
                        cheat_state_aux = dict([('model',copy.deepcopy(model_aux.state_dict())),
                                        ('optim',copy.deepcopy(optimizer_aux.state_dict()))])
                    model_aux.train()
            


        state = dict([('model',copy.deepcopy(model.state_dict())),
                                         ('optim',copy.deepcopy(optimizer.state_dict()))])
        return state,cheat_state

