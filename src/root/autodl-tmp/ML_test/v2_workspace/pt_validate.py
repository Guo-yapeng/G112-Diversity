"""Standalone scoring of a v2 pretrained experiment with its own EMA."""
import argparse
import json
from pathlib import Path
import v2_entry as v
from v2_validate import validate,self_test,make_loader


def main():
    from pt_run import verify_run, read_checkpoint, initialize, environment
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--checkpoint',choices=['best','last'],default='best')
    args=ap.parse_args()
    environment(42)
    self_test()
    cfg=verify_run(args.run)
    loader=make_loader(v.V2Dataset(cfg['fold'],'val'),cfg['batch'],2,cfg['seed'])
    model,_=initialize()
    state=read_checkpoint(args.run,args.checkpoint,cfg)
    model.load_state_dict(state['ema'],strict=True)
    result=validate(model.cuda(),cfg['mode'],loader)
    print(json.dumps(dict(epoch=state['epoch'],**result),allow_nan=False))


if __name__=='__main__':
    main()
