# Weights

`scripts/train.py` and `scripts/train_ddp.py` save the checkpoint with the best validation F1 here (`--output_dir`,
default `./weights`). The frame-level Swin Transformer that V-NAW starts from is trained with
[NLA](https://github.com/jungyu0413/NLA) on FERPlus, RAF-DB and AffectNet; set its path in `vnaw/model.py`.
