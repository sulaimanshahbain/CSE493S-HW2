# train.py

import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import random
import numpy as np

from model import GPT,GPTConfig

# hyperparameters
block_size = 32
batch_size = 1
n_layer = 1
n_head = 4
n_embd =64
dropout =0.1
max_iters = 20000
eval_interval =100
lr= 1e-3
seed= 42

model_out_path ="memorize.pt"

device = "cuda" if torch.cuda.is_available() else ("cpu")

torch.manual_seed(seed)
random.seed(seed)
np.random.seed(seed)

class MemorizeDataset(Dataset):
    def __init__(self):
        self.text  = "I love machine learning"
        self.chars =sorted(set(self.text))
        self.vocab_size =len(self.chars)

        self.stoi ={ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}

        self.encode = lambda s: [self.stoi[c] for c in s]
        ids =self.encode(self.text) 
        self.x  = torch.tensor(ids[:-1]) # input
        self.y =torch.tensor(ids[1:]) # targets

        # mask first prediction
        self.y[0] =-100                  

    def __len__(self): 
        return (1)

    def __getitem__(self, _):
        return self.x, self.y

# dataloader + model setup
dataset = MemorizeDataset()
train_loader =DataLoader(dataset,batch_size=batch_size, shuffle=True)

model_config = GPTConfig(
    block_size=block_size,
    vocab_size= dataset.vocab_size,
    n_layer= n_layer,
    n_head=  n_head,
    n_embd=n_embd,
    dropout=dropout
)
model = (GPT(model_config).to(device))

optimizer =model.configure_optimizers(
    weight_decay = 0.0,
    learning_rate=lr,
    betas=((0.9,0.95)),
    device_type = device
)

# traingng loop
for iter in range(max_iters):
    model.train()
    total_loss = 0.0 # may change

    for x, y in train_loader:
        x, y =x.to(device), y.to(device)
        logits= model(x)
        loss =F.cross_entropy(
            logits.view(-1,  logits.size(-1)),
            y.repeat(batch_size,1).view(-1),
            ignore_index =-100)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss = total_loss +loss.item()
    
    # logging every eval_interval
    if (iter %eval_interval == 0 ) or (iter == max_iters -1):
        avg_loss = (total_loss /len(train_loader))
        print(f"current step {iter}: train loss {avg_loss:.4f}")

# saving model
torch.save({
    'model_state_dict': model.state_dict(),
    'config':model_config,
    'stoi': dataset.stoi,
    'itos':dataset.itos
}, model_out_path)

print(f"model saved")
