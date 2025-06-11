# datasets.py
import torch
from torch.utils.data import Dataset
from pathlib import Path

# vocabulary / mappings
CHARS = list("0123456789 +-/= ") # space in end for padding
stoi  = {ch: i for i,ch in enumerate(CHARS)}
itos  = {i: ch for ch, i in stoi.items()}
vocab_size = len(CHARS)

# string into list of token indexes
def encode(line: str):
    return [stoi[c] for c in line]

# dataset of equations
class EquationDataset(Dataset):
    def __init__(self,txt_path: str,block_size: int= 32):
        raw_lines =(Path(txt_path).read_text().strip().splitlines())

        self.seqs =[]
        self.block= block_size

        for ln in raw_lines:
            ids = encode(ln.rstrip())  # strip newline
            if len(ids) >=block_size:
                raise ValueError(f"Seq len {len(ids)} more than or same than block_size")

            # pad with spaces to fit block
            pad= ([stoi[" "]])* (block_size- len(ids))
            ids= (ids +pad)
            x =torch.tensor(ids[:-1], dtype=torch.long )
            y =torch.tensor(ids[1:],dtype=torch.long )

            # mask tokens on lhs of =, so RHS is only counted
            if "=" in ln:
                eq_pos =(ln.index( "="))
                y[:eq_pos+1] =-100  # ignored in loss
            self.seqs.append(((x,y)))

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        return self.seqs[idx]
