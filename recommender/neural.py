"""Optional CPU PyTorch neural collaborative filtering with seeded negative sampling."""
import numpy as np
import torch
from torch import nn

class Net(nn.Module):
    def __init__(self,n_users,n_items,dim=24):
        super().__init__()
        self.user=nn.Embedding(n_users,dim)
        self.item=nn.Embedding(n_items,dim)
        self.mlp=nn.Sequential(nn.Linear(dim*3,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,1))
    def forward(self,u,i):
        a,b=self.user(u),self.item(i)
        return self.mlp(torch.cat([a,b,a*b],dim=-1)).squeeze(-1)

class NeuralCF:
    def __init__(self,engine,epochs=8,negatives=3,batch_size=512):
        torch.manual_seed(engine.seed)
        torch.set_num_threads(1)
        rng=np.random.default_rng(engine.seed)
        self.model=Net(len(engine.user_ids),len(engine.ids))
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=.005,weight_decay=1e-4)
        loss_fn=nn.BCEWithLogitsLoss()
        us,its=engine.interactions.nonzero()
        if not len(us): raise ValueError("No positive train ratings for neural CF")
        known={engine.user_index[u]:set(x[0]) for u,x in engine.history.items()}
        # Never label previously observed ratings as sampled negatives.
        candidates={u:np.array(sorted(set(range(len(engine.ids)))-s),dtype=int) for u,s in known.items()}
        self.losses=[]
        for _ in range(epochs):
            U=[]; I=[]; Y=[]
            for u,i in zip(us,its):
                U.append(u); I.append(i); Y.append(1.)
                choices=candidates[u]
                if len(choices):
                    sampled=rng.choice(choices,negatives,replace=True)
                    U.extend([u]*negatives); I.extend(sampled); Y.extend([0.]*negatives)
            U=torch.tensor(U,dtype=torch.long); I=torch.tensor(I,dtype=torch.long); Y=torch.tensor(Y,dtype=torch.float32)
            perm=rng.permutation(len(Y)); running=0
            self.model.train()
            for idx in range(0,len(Y),batch_size):
                b=perm[idx:idx+batch_size]
                optimizer.zero_grad()
                loss=loss_fn(self.model(U[b],I[b]),Y[b]); loss.backward(); optimizer.step()
                running+=loss.item()*len(b)
            self.losses.append(running/len(Y))
        self.model.eval()
    def scores(self,user,n_items):
        with torch.no_grad():
            return self.model(torch.full((n_items,),user,dtype=torch.long),torch.arange(n_items)).numpy()
