# generate_mod_data.py

import argparse, random, os
import argparse, random, os  

OPS = {"add": "+", "sub":"-", "div":"/"}

# compute modular inverse
def mod_inverse(b,p):
    return pow(b,-1, p)

# format a line like "a + b = c"
def make_line(a,b, c, op_sym):
    return f"{a} {op_sym} {b} = {c}"

# make all possible modular equations for given op
def all_eqns(p, op):
    sym = OPS[op]
    for a in range(p):    
        for b in range(p):    
            if op =="add":
                c = (a +b)% p
            elif op == "sub":
                c = ((a-b) % p)
            else:         # div
                if b ==0:        # no inverse for 0
                    continue

                # b and p are coprime
                c = ((a * pow(b,-1, p))% p)
            yield make_line(a,b, c, sym)

# saving lines to file
def dump(split,lines, root):
    path = os.path.join(root,f"{split}.txt")
    with open(path, "w") as fh:
        fh.write(("\n".join(lines)))

# parse args and generate dataset
def main():
    ap =argparse.ArgumentParser()
    ap.add_argument("--p",  type=int,choices=[ 97, 113 ], required=True)
    ap.add_argument("--op",choices=["add","sub","div"], required=True)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--val_frac", type=float,default=0.10)
    ap.add_argument("--test_frac",type=float, default=0.10)
    args =ap.parse_args()

    rng = random.Random(args.seed)
    eqns= (list(all_eqns(args.p,args.op)))
    rng.shuffle(eqns) # shuffle splits are random

    n =len(eqns) # size
    n_val  = ( int(n* args.val_frac))
    n_test= (int(n* args.test_frac) )
    n_train = (n- n_val -n_test)

    root =f"data/{args.op}_p{args.p}"
    os.makedirs(root,exist_ok=True)

    # write out splits
    dump("train",eqns[:n_train], root)
    dump("val", eqns[n_train:n_train + n_val],root)
    dump("test", eqns[-n_test:], root)

if __name__ == "__main__":
    main()
