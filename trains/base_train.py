import torch
import torch.nn.functional as F
import copy
class BaseTrain :
    def __init__(self):
        pass

    def train(self,parser_dict):
        epochs= parser_dict["epochs"]
        model=parser_dict["model"]
        optimizer=parser_dict["optimizer"]
        cora=parser_dict["cora"]
        train_masks=parser_dict["train_masks"]
        #test_masks=parser_dict["test_masks"]
        val_masks = parser_dict["val_masks"]
        pseudo_masks = parser_dict["pseudo_masks"]

        val_masks= pseudo_masks
        cheat_best=0
        cheat_state=None
        val_state=None

        #预训练
        for epoch in range(epochs):
            optimizer.zero_grad()
            out = model(cora)
            loss = F.nll_loss(out[train_masks], cora.y[train_masks])
            loss.backward()
            optimizer.step()
    
            
            if((epoch + 1)% 1 == 0):
                model.eval()
                _, pred = model(cora).max(dim=1)
                cheat_correct=int(pred[val_masks].eq(cora.y[val_masks]).sum().item())
                cheat_acc = cheat_correct / len(cora.y[val_masks])
                if cheat_acc > cheat_best:
                    cheat_best=cheat_acc
                    cheat_state = dict([('model',copy.deepcopy(model.state_dict())),
                                     ('optim',copy.deepcopy(optimizer.state_dict()))])
                model.train()
        state = dict([('model',copy.deepcopy(model.state_dict())),
                                        ('optim',copy.deepcopy(optimizer.state_dict()))])

        return state,cheat_state

