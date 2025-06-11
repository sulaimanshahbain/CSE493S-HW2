# inference.py

import argparse, torch, torch.nn.functional as F
from model import GPT

# load a saved model checkpoint
def load_checkpoint(path):
    ckpt = torch.load(path, map_location="cpu",weights_only=False)
    cfg =ckpt["config"]        
    model = GPT(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    stoi,itos =(ckpt["stoi"],ckpt["itos"])

    return ((model, stoi, itos))

# generate text
@torch.no_grad()
def generate(model,stoi,itos,prompt, num_tokens= 50, temperature= 1.0,top_k =None):
    device = next(model.parameters()).device
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda l: ''.join([itos[i] for i in l])

    idx = torch.tensor([encode(prompt)], dtype=torch.long).to(device)
    for _ in range(num_tokens):
        idx_cond = idx if idx.size(1) <= model.config.block_size else idx[:,-model.config.block_size:]
        logits = (model(idx_cond)[:, -1, :] /temperature)

        if top_k is not None: # not emoty case
            v, _ = torch.topk(logits, k=top_k)
            logits[logits < v[:,[-1]]] = -float("Inf")

        probs=F.softmax(logits, dim =-1)
        next_id= (torch.multinomial(probs, num_samples =1))
        idx =torch.cat([idx,next_id], dim = 1)

    return decode(idx[0].tolist())

# parse args and run generation
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt",   required=True, help="path to *.pt checkpoint")
    ap.add_argument("--prompt",required=True,help="prompt text")
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--temp", type=float,default=1.0)
    ap.add_argument("--top_k",type=int, default=None)
    args = ap.parse_args()

    model, stoi,itos =load_checkpoint(args.ckpt)
    out = generate(model,stoi,itos, args.prompt,
                   num_tokens=args.tokens,
                   temperature=args.temp,
                   top_k=args.top_k)
    print(out) # debug

# run script
if __name__ == "__main__":
    main()
