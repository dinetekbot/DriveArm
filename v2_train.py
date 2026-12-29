"""Linux single-GPU runner, using LeRobot's optimizer and native resume."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import torch
import fetch_smolvla as fetch
import v2_protocol as protocol

fetch.VLM = Path("outputs/smolvlm-fp32")
import train_colab as tc
from verified_run import verify

tc.DATA = protocol.DATA/"train"
tc.INIT = Path("outputs/init-v2")
tc.RUN = Path("outputs/v2-run")
tc.STEPS = protocol.STEPS


def reserve():
    used = int(subprocess.check_output(["du","-sB1","."]).split()[0])
    if used > 36*2**30 or shutil.disk_usage(".").free < 5*2**30:
        raise RuntimeError("Checkpoint reserve unavailable")


def main(mode):
    assert __debug__ and mode in ("new","resume")
    assert protocol.read(protocol.FINAL)==protocol.freeze(protocol.DATA,protocol.DEV)
    bounds, seq = protocol.sampling(protocol.DATA)
    reserve()
    torch.manual_seed(21)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    cp = tc.RUN/"checkpoints"
    start, resume = 0, None
    if mode == "resume":
        resume = (cp/"last").resolve(strict=True)
        assert resume.parent==cp.resolve()
        start = int(resume.name)
        for file, expected in protocol.read(Path(f"logs/v2-verified-{start:06d}.json"))["sha256"].items():
            assert protocol.digest(resume/file)==expected
    else:
        assert not tc.RUN.exists()
    assert not any((cp/f"{i:06d}").exists() for i in range(start+1250,tc.STEPS+1,1250))
    tc.preflight("cuda", episodes=84, frames=16444)
    sys.argv = sys.argv[:1]
    original = torch.utils.data.DataLoader.__init__
    def balanced(loader, dataset, **kwargs):
        assert len(dataset)==16444 and kwargs["batch_size"]==4
        for i,(a,b) in enumerate(bounds):
            meta = dataset.meta.episodes[i]
            assert (meta["dataset_from_index"],meta["dataset_to_index"])==(a,b)
        torch.utils.data.DataLoader.__init__ = original
        kwargs.update(shuffle=False, sampler=seq[4*start:])
        print("Balanced sampler active",start,len(kwargs["sampler"]))
        original(loader, dataset, **kwargs)
    torch.utils.data.DataLoader.__init__ = balanced
    update = tc.official.update_policy
    cursor = start*4
    def checked_update(metrics,policy,batch,*args,**kwargs):
        nonlocal cursor
        assert batch["index"].reshape(-1).tolist()==seq[cursor:cursor+4]
        if cursor==start*4:
            assert all(p.dtype==torch.float32 for p in policy.parameters())
        cursor += 4
        return update(metrics,policy,batch,*args,**kwargs)
    tc.official.update_policy = checked_update
    save = tc.official.save_checkpoint
    def checked_save(**kw):
        assert cursor==kw["step"]*4
        reserve()
        save(**kw)
        verify(kw["checkpoint_dir"],kw["step"],steps=tc.STEPS,prefix="v2-verified")
    tc.official.save_checkpoint = checked_save
    assert start in (0,1250,2500,3750,5000,6250,7500,8750)
    tc.train(4,False,resume=resume,save_every=1250,saves=4-(start//1250)%4)


if __name__=="__main__":
    main(sys.argv[1])
