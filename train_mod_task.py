# train_mod_task.py
# takes from train.py

import torch, argparse, random, os
import torch.nn.functional as F
from torch.utils.data import DataLoader
from model import GPT, GPTConfig
from datasets import EquationDataset,vocab_size, stoi,itos

# set random seeds
def set_seed(s):
    random.seed(s); torch.manual_seed(s);torch.cuda.manual_seed_all(s)

# find accuracy on RHS of eq.
def rhs_accuracy(logits, y):
    pred  = logits.argmax(dim=-1)
    mask  =y !=-100
    hits  = (((pred == y) &mask).sum().item())
    total= mask.sum().item()
    return (hits /total if total else 0.0)

def main():
    # args for the task cfg
    ap = argparse.ArgumentParser()
    ap.add_argument("--op", choices=["add", "sub","div"], required=True)
    ap.add_argument("--p",     type=int,  choices=[97, 113],required=True )
    ap.add_argument("--layers",type=int,choices=[1,2], required=True)
    ap.add_argument("--seed", type=int,default=0)
    ap.add_argument("--steps", type=int, default=6_000)
    ap.add_argument("--eval_every", type=int, default=1_000 )
    ap.add_argument("--bsz",   type=int,  default=64)
    ap.add_argument("--lr",type=float,default=2e-4)
    args =ap.parse_args()

    set_seed(args.seed)
    dev = ("cuda" if torch.cuda.is_available() else "cpu")

    # loading datasets
    root = f"data/{args.op}_p{args.p}"
    train_ds = EquationDataset(f"{root}/train.txt")
    val_ds =EquationDataset(f"{root}/val.txt")
    test_ds =EquationDataset(f"{root}/test.txt")

    train_loader = DataLoader(train_ds,batch_size=args.bsz, shuffle=True)
    val_loader  = DataLoader(val_ds, batch_size=args.bsz)
    test_loader = DataLoader(test_ds, batch_size=args.bsz)

    # make model
    cfg = GPTConfig(
        block_size = 31, # "a+b =c" fits in 31 chars
        vocab_size = vocab_size,
        n_layer    =args.layers,
        n_head     = 4,
        n_embd     =128,
        dropout    =0.1,
    )
    model = GPT(cfg).to(dev)
    optim = model.configure_optimizers(
        weight_decay =1e-2,
        learning_rate= args.lr, # changed for ablation
        betas = ((0.90,0.95)),
        device_type =dev, # may not be needed
    )

    # helper func to eval model
    def run(loader, train=False):
        if train: model.train()
        else: model.eval()
        tot_loss = tot_acc =n_batches =0
        with torch.set_grad_enabled(train):
            for xb, yb in loader:
                xb, yb =xb.to(dev),yb.to(dev)
                logits = model(xb)
                loss =F.cross_entropy(
                    logits.view(-1,logits.size(-1)),
                    yb.view( -1),
                    ignore_index =-100,
                )

                if train:
                    optim.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_((model.parameters(),1.0)) # come back to this
                    optim.step()
                tot_loss = (tot_loss+ loss.item())
                tot_acc =(tot_acc +rhs_accuracy(logits,yb))
                n_batches += 1
        return (tot_loss /n_batches, (tot_acc/n_batches))

    # training loop
    os.makedirs("logs",exist_ok= True)
    os.makedirs("ckpts",  exist_ok= True)

    log_f= f"logs/{args.op}_p{args.p}_L{args.layers}_seed{args.seed}.log" # format is off
    lf = open(log_f,"w")
    
    step = 0    # start as 0 since while
    while step <args.steps:
        for xb, yb in train_loader:          # one mini‑batch → one step
            xb, yb =xb.to(dev), yb.to(dev)
            model.train()
            logits = model(xb)
            loss =F.cross_entropy(
                logits.view(-1,logits.size(-1)),
                yb.view((-1)),
                ignore_index =-100,
            )
            optim.zero_grad(); loss.backward(); optim.step()
            step = step +1

            # log val/test every eval_every steps
            if step % args.eval_every == 0 or step == args.steps:
                val_loss, val_acc   = run(val_loader)
                test_loss, test_acc = run(test_loader)
                msg = (f"[{step:6d}] " # build string
                       f"train_loss={loss.item():.4f}  "
                       f"val={val_loss:.4f}/{val_acc:.3f}  "
                       f"test_acc={test_acc:.3f}")
                lf.write(msg+"\n"); 
                lf.flush()

            if step >=args.steps: # circuit
                break
    lf.close()

    # saving the model
    ckpt = {
        "config":cfg,
        "model_state_dict":model.state_dict(),
        "stoi": stoi, 
        "itos":itos,
    }
    out = f"ckpts/{args.op}_p{args.p}_L{args.layers}_seed{args.seed}.pt"
    torch.save((ckpt,out))
    print("model saved: ",out)

if __name__ == "__main__":
    main()
