#! /opt/venv/bin/python3

import torch as t
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from datasets import load_dataset
import copy

t.manual_seed(0)
dev = "cuda" if t.cuda.is_available() else "cpu"


ds = load_dataset("uoft-cs/cifar10")
to_t = transforms.ToTensor()

def tf(batch):
    batch["img"] = [to_t(im) for im in batch["img"]]
    return batch

tds = ds["train"].with_transform(tf)
vds = ds["test"].with_transform(tf)

#tds = datasets.CIFAR10("+data", train=True, download=True, transform = transforms.ToTensor())
#vds = datasets.CIFAR10("+data", train=False, download=True, transform = transforms.ToTensor())

tdl = DataLoader(tds, batch_size=64, shuffle=True)
vdl = DataLoader(vds, batch_size=64, shuffle=True)

loss_fn = nn.CrossEntropyLoss()
model = nn.Sequential(
    nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
    nn.ReLU(),          # 32x32
    nn.MaxPool2d(2),    # 16x16
    nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1), # 16x16
    nn.ReLU(),
    nn.MaxPool2d(2), # 8x8
    nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1), # 8x8
    nn.ReLU(),
    nn.MaxPool2d(2), # 4x4
    nn.Flatten(),
    nn.Linear(4*4*64, 10)
)
#opt = t.optim.SGD(model.parameters(), lr=0.001)
opt = t.optim.Adam(model.parameters(), lr=0.001)



def train(model, tdl, vdl, opt):
    best_epoch = -1
    best_tacc = 0
    best_vacc = 0
    best_model_state = copy.deepcopy(model.state_dict())
    model.to(dev)
    
    patience_max = 2
    patience = 0


    for e in range(20):
        for b in tdl:
            x, y = b["img"], b["label"]
            xdev = x.to(dev)
            ydev = y.to(dev)
            pred = model(xdev)
            loss = loss_fn(pred, ydev)
            loss.backward()
            opt.step()
            opt.zero_grad()
        with t.no_grad():
            sum_loss = 0
            n = 0
            for b in vdl:
                x, y = b["img"], b["label"]
                xdev = x.to(dev)
                ydev = y.to(dev)
                pred = model(xdev)
                sum_loss += loss_fn(pred, ydev)
                n += 1
            acc_equ = 0
            acc_tot = 0
            for b in vdl:
                xxb, yyb = b["img"], b["label"]
                xxb = xxb.to(dev)
                yyb = yyb.to(dev)
                pred = model(xxb)    # [64, 10]
                pred = pred.argmax(dim=1)
                equ = yyb == pred
                equ = equ.to(int)
                acc_equ += equ.sum()
                acc_tot += len(equ)

            tacc_equ = 0
            tacc_tot = 0
            for b in tdl:
                xxb, yyb = b["img"], b["label"]
                xxb = xxb.to(dev)
                yyb = yyb.to(dev)
                pred = model(xxb)    # [64, 10]
                pred = pred.argmax(dim=1)
                equ = yyb == pred
                equ = equ.to(int)
                tacc_equ += equ.sum()
                tacc_tot += len(equ)
            vacc = acc_equ/acc_tot
            tacc = tacc_equ/tacc_tot
            print(f"epoch = {e} loss = {sum_loss/n} taccuracy = {tacc} vaccuracy = {vacc}")
            if best_vacc < vacc:
                best_epoch = e
                best_tacc = tacc
                best_vacc = vacc
                #best_model = copy.deepcopy(model).to('cpu')
                best_model_state = {k: v.clone() if v.device.type == 'cpu' else v.cpu() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= patience_max:
                    return e, best_model_state, best_tacc, best_vacc
    return best_epoch, best_model_state, best_tacc, best_vacc

epoch, state, tacc, vacc = train(model, tdl, vdl, opt)
print(f"epoch = {epoch} taccuracy = {tacc} vaccuracy = {vacc}")
t.save(state, '+trained.pt')




