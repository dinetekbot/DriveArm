"""Two-process, stop-and-wait DriveArm bridge. No hardware command topics."""
import argparse
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import queue
import secrets
import threading
import time

import numpy as np

import cw_link as cw
from cw_release import check, digest, SHA
from cw_monitor import decode, own


def canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


class Link:
    def __init__(self, mqtt, key, role, mode):
        self.mqtt = mqtt
        self.key = bytes.fromhex(key)
        check(len(self.key) == 32, "Use a fresh 32-byte shared session key")
        self.sid = hashlib.sha256(self.key).hexdigest()[:32]
        self.mode = mode
        self.inbox = queue.Queue(8)
        self.conflict = threading.Event()
        self.rejected = 0
        self.echo = threading.Event()
        self.expected = None
        self.role = role
        self.guard = cw.JOINT_UPDATE_TOPIC_SLUG.format(twin_uuid=cw.TWIN)
        base = f"cyberwave/twin/{cw.TWIN}/drivearm/{self.sid}/"
        topics = [base+"observation", base+"action"]
        self.tx, self.rx = topics if role == "runtime" else topics[::-1]

    def connect(self):
        m = self.mqtt
        m.connect()
        print("Connect", m.connected, m.disconnect_count, flush=True)
        m.subscribe(self.guard, self.guard_update)
        m.subscribe(self.rx, self.receive, qos=1)
        until = time.monotonic()+15
        while not (m.is_subscribed(self.guard) and m.is_subscribed(self.rx)):
            check(time.monotonic()<until, "Broker subscription not acknowledged")
            time.sleep(.1)
        time.sleep(2)
        print("Guard",m.connected,m.disconnect_count,m.is_subscribed(self.rx),m.is_subscribed(self.guard),flush=True)
        self.safe()
        print("Subscribed", self.sid[:8], flush=True)

    def guard_update(self, payload):
        if (self.mode != "policy" or not isinstance(payload, dict)
                or not own(payload, self.sid)):
            self.conflict.set()
        elif self.role == "runtime":
            if self.expected is None or any(payload.get(k) != v for k, v in self.expected.items()):
                self.conflict.set()
            else:
                self.echo.set()

    def mirror(self, d, action):
        """Report measured positions and the applied setpoints, never drive from echoes."""
        self.safe()
        positions = dict(zip(cw.NAMES, d.qpos[7:13].tolist(), strict=True))
        targets = dict(zip(cw.NAMES, action.tolist(), strict=True))
        stamp = time.time()
        self.echo.clear()
        self.expected = dict(timestamp=stamp, positions=positions, applied_position_targets=targets)
        self.mqtt.update_joints_state(
            cw.TWIN, positions, source_type="sim", session_id=self.sid,
            timestamp=stamp, as_targets=False, applied_position_targets=targets,
        )
        check(self.echo.wait(5), "Missing twin joint telemetry echo")
        self.safe()
        self.expected = None

    def safe(self):
        m = self.mqtt
        check(not self.conflict.is_set(), "Competing controller or overflow")
        check(m.connected and not m.disconnect_count and m.is_subscribed(self.guard)
              and m.is_subscribed(self.rx), "Cyberwave disconnected")

    def receive(self, payload):
        try:
            msg = payload["message"]
            mac = hmac.digest(self.key, self.rx.encode()+canonical(msg), "sha256").hex()
            if not hmac.compare_digest(mac,payload["mac"]) or msg["mode"]!=self.mode or msg["session"]!=self.sid:
                raise ValueError
            self.inbox.put_nowait(msg)
        except queue.Full:
            self.conflict.set()
        except (ValueError, KeyError, TypeError, OverflowError):
            self.rejected += 1

    def send(self, **data):
        self.safe()
        msg = dict(data, mode=self.mode, session=self.sid)
        mac = hmac.digest(self.key, self.tx.encode()+canonical(msg), "sha256").hex()
        check(self.mqtt.publish(self.tx, {"message":msg,"mac":mac}, qos=1), "Publish failed")

    def wait(self, kind, tick, deadline, **match):
        while True:
            self.safe()
            left = deadline-time.monotonic()
            if left<=0:
                raise TimeoutError("No matching "+kind+" before deadline")
            try:
                msg = self.inbox.get(timeout=min(.1,left))
            except queue.Empty:
                continue
            if msg.get("kind")==kind and msg.get("tick")==tick and all(msg.get(k)==v for k,v in match.items()):
                self.safe()
                check(time.monotonic()<deadline,"Expired message")
                return msg
            self.rejected += 1


def idle(c):
    cw.quiet(c)
    check(not c.twins.get_raw(cw.TWIN).controller_policy_uuid, "Assigned controller")
    check(not any(w.workspace_uuid==cw.WORKSPACE and w.is_active and w.is_running()
                  for w in c.workflows.list()), "Active workflow")


def handshake(link, role):
    end = time.monotonic()+90
    if role=="worker":
        hello = link.wait("hello",-1,end)
        worker = secrets.token_hex(16)
        link.send(kind="ready",tick=-1,nonce=hello["nonce"],worker=worker)
    else:
        nonce = secrets.token_hex(16)
        link.send(kind="hello",tick=-1,nonce=nonce)
        worker = link.wait("ready",-1,end,nonce=nonce)["worker"]
    return worker


def observation(sample):
    decode(sample)
    return {k:sample[k] for k in ("step","sim","q","rgb")}


def unpack(data,i):
    check(set(data)=={"step","sim","q","rgb"} and data["step"]==i, "Wrong observation")
    # Decoder also checks monitor-only fields. Never transmit these to inference.
    rgb = decode(dict(data,mode="V2-7500",v=[0]*6,wheel=0))
    return rgb,np.asarray(data["q"],np.float32)


def policy_fn(args):
    import torch
    from deployment import select_device
    args.device = select_device(torch, args.device)
    from drivearm_policy import load,predict
    folder = args.policy
    check(folder is not None and digest(folder/"model.safetensors")==SHA,"Wrong V2-7500")
    manifest=json.loads(Path("docs/v2-verified-007500.json").read_text())
    for path,sha in manifest["sha256"].items():
        if path.startswith("pretrained_model/policy_") and path.endswith(".safetensors"):
            check(digest(folder/Path(path).name)==sha,"Wrong normalization")
    torch.set_num_threads(1)
    torch.manual_seed(21)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    bundle=load(folder,args.device)
    torch.manual_seed(21)
    check(all(x.dtype==torch.float32 for x in bundle[0].parameters()),"Expected FP32")
    return lambda rgb,q: predict(bundle,torch.from_numpy(rgb).permute(2,0,1).float()/255,
                                  torch.from_numpy(q))[0].tolist()


def serve(link,worker,args,infer):
    from cw_execution import BASE
    if args.mode=="replay":
        check(digest(BASE)=="48d8ade2ee060b3381774b3cfa4178e023cd87d666c5b87c921e530b4ba23864","Wrong trace")
        actions=[row[4:] for row in json.loads(BASE.read_text())["trace"]]
    for i in range(args.ticks):
        req=link.wait("observe",i,time.monotonic()+60,worker=worker)
        start=time.monotonic()
        rgb,q=unpack(req["data"],i)
        action=actions[i] if args.mode=="replay" else infer(rgb,q)
        link.send(kind="act",tick=i,worker=worker,nonce=req["nonce"],
                  fingerprint=hashlib.sha256(canonical(req["data"])).hexdigest(),
                  action=action,processing=time.monotonic()-start)
    link.wait("done",args.ticks,time.monotonic()+60,worker=worker)


def exchange(link,worker,i,data,timeout):
    nonce=secrets.token_hex(16)
    start=time.monotonic()
    link.send(kind="observe",tick=i,worker=worker,nonce=nonce,data=data)
    resp=link.wait("act",i,start+timeout,nonce=nonce,worker=worker,
                   fingerprint=hashlib.sha256(canonical(data)).hexdigest())
    elapsed=time.monotonic()-start
    values=resp["action"]
    check(isinstance(values,list) and len(values)==6 and
          all(type(x) in (int,float) and np.isfinite(x) for x in values),"Invalid targets")
    return np.array(values,float),elapsed,resp["processing"]


def run(args,c,link,worker,infer):
    if args.role=="worker":
        return serve(link,worker,args,infer)
    from cw_execution import new_scene,step,reference
    from cw_source import packet
    from contextlib import ExitStack
    import stress
    import drive
    case,road,m,d=new_scene()
    replay=args.mode=="replay"
    if replay:
        samples,expected=reference()
    folder=Path("outputs/cw-loop")
    folder.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        out=stack.enter_context((folder/(link.sid+".jsonl")).open("x"))
        if not replay:
            camera=stack.enter_context(stress.mj.Renderer(m,height=200,width=320,max_geom=10000))
        start=time.monotonic()
        waiting=False
        complete=0
        try:
            for i in range(args.ticks):
                link.safe()
                before=d.time
                pose=d.qpos.copy()
                if replay:
                    sample=samples[i]
                    check(np.allclose(sample["q"],pose[7:13],atol=1e-7,rtol=0),"Replay drift")
                else:
                    sample=packet(stress.camera(drive.observation(camera,d),case),d,"V2-7500")
                check(sample["step"]==i and abs(sample["sim"]-before)<1e-7,"State mismatch")
                data=observation(sample)
                data["q"]=pose[7:13].tolist()
                sent=time.monotonic()
                waiting=True
                action,rtt,processing=exchange(link,worker,i,data,30)
                waiting=False
                if replay:
                    check(np.array_equal(action,expected[i]),"Replay action mismatch")
                idle(c)
                link.safe()
                check(time.monotonic()-sent<30 and d.time==before and np.array_equal(d.qpos,pose),
                      "Stale or advanced simulation")
                limits = m.actuator_ctrlrange[:6]
                check(np.all((action >= limits[:,0]) & (action <= limits[:,1])), "Target outside motor limits")
                row=step(case,road,m,d,action,audit=True)
                check(abs(d.time-before-.1)<1e-10,"Clock mismatch")
                if not replay:
                    link.mirror(d, action)
                    row.update(applied_targets=action.tolist(), telemetry_echo=True)
                complete+=1
                row.update(tick=i,wheel=float(d.sensor("angle").data[0]),rtt_ms=1000*rtt,
                           worker_ms=1000*processing,transport_ms=1000*(rtt-processing))
                print(json.dumps(row),file=out,flush=True)
                print("Applied",i,round(d.time,2),round(rtt*1000,1),flush=True)
                if row["clearance_m"]<=0 or row["progress"]>=case.length:
                    break
            link.send(kind="done",tick=args.ticks,worker=worker)
        finally:
            print(json.dumps(dict(mode=args.mode,completed=complete,sim_s=d.time,
                  wall_s=time.monotonic()-start,unanswered=int(waiting),rejected=link.rejected)),
                  file=out,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=("runtime","worker"))
    parser.add_argument("mode",choices=("probe","replay","policy"))
    parser.add_argument("--ticks",type=int,default=3,choices=range(1,146),metavar="1..145")
    parser.add_argument("--policy",type=Path)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    key = os.environ.pop("DRIVEARM_SESSION")
    infer=policy_fn(args) if args.role=="worker" and args.mode=="policy" else None
    with cw.client() as c:
        cw.inspect(c)
        idle(c)
        link = Link(c.mqtt,key,args.role,args.mode)
        link.connect()
        worker = handshake(link,args.role)
        print("Broker handshake passed", flush=True)
        if args.mode!="probe":
            run(args,c,link,worker,infer)
        time.sleep(1)


if __name__=="__main__":
    main()
