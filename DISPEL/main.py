from config import finalize_paths, parse_config
from cores.pretrain_trainer import Pretrainer
from downstream.adapt_trainer import AdaptTrainer

def main():
    args = parse_config()
    finalize_paths(args)

    #if args.run_type in {"pretrain", "full"}:
    Pretrainer(args).train()
    #if args.run_type in {"adapt", "full"}:
    res = AdaptTrainer(args).train()



if __name__ == "__main__":
    main()
