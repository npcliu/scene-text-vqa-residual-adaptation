"""Vision-only CLI; use only after the P5 parity and recovery validation gates."""
from .train_maa_resumable import main,parse_args

if __name__=='__main__':
    arguments=parse_args()
    arguments.vision_only=True
    raise SystemExit(main(arguments))
