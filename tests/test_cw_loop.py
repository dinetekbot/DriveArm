import secrets
import time
import unittest
from unittest.mock import Mock
import numpy as np
from cw_loop import Link,exchange,unpack,canonical
import hashlib


class LoopTest(unittest.TestCase):
    def setUp(self):
        key=secrets.token_hex(32)
        def make(role):
            mqtt=Mock(connected=True,disconnect_count=0)
            mqtt.is_subscribed.return_value=True
            return Link(mqtt,key,role,"replay")
        self.sim=make("runtime")
        self.worker=make("worker")
        self.worker.mqtt.publish.side_effect=lambda topic,payload,qos: self.sim.receive(payload) or True

    def test_reject_before_apply(self):
        def answer(topic,payload,qos):
            m=payload["message"]
            reply=dict(kind="act",tick=0,worker="worker",nonce=m["nonce"],
                       fingerprint=hashlib.sha256(canonical(m["data"])).hexdigest(),
                       processing=0.,action=list(range(6)))
            for bad in (dict(worker="foreign"),dict(tick=-1),dict(nonce="old"),dict(fingerprint="bad")):
                self.worker.send(**(reply|bad))
            self.worker.send(**reply)
            self.worker.send(**reply)
            return True
        self.sim.mqtt.publish.side_effect=answer
        y,_,_=exchange(self.sim,"worker",0,{},1)
        np.testing.assert_array_equal(y,np.arange(6))
        self.assertEqual(self.sim.rejected,4)
        with self.assertRaises(TimeoutError):
            self.sim.wait("act",1,time.monotonic()+.01)

    def test_guard(self):
        self.sim.receive({"message":{},"mac":"bad"})
        self.assertEqual(self.sim.rejected,1)
        self.sim.mqtt.disconnect_count=1
        with self.assertRaises(ValueError):
            self.sim.safe()
        self.sim.mqtt.disconnect_count=0
        self.sim.conflict.set()
        with self.assertRaises(ValueError):
            self.sim.safe()

    def test_clock(self):
        with self.assertRaises(ValueError):
            unpack(dict(step=0,sim=.1,q=[0]*6,rgb=""),0)

    def test_no_broker_reply(self):
        with self.assertRaises(TimeoutError):
            exchange(self.sim,"worker",0,{},.01)

class MirrorTest(unittest.TestCase):
    def test_measured_and_applied_are_distinct(self):
        mqtt = Mock(connected=True, disconnect_count=0)
        link = Link(mqtt, secrets.token_hex(32), "runtime", "policy")
        def echo(twin, positions, **kwargs):
            self.assertFalse(kwargs.pop("as_targets"))
            self.assertEqual(positions["_6"], 12)
            self.assertEqual(kwargs["applied_position_targets"]["_6"], 5)
            link.guard_update(dict(positions=positions, **kwargs))
        mqtt.update_joints_state.side_effect = echo
        link.mirror(Mock(qpos=np.arange(13)), np.arange(6))
        link.guard_update(dict(session_id=link.sid, source_type="sim", target_positions={}))
        with self.assertRaises(ValueError):
            link.safe()

    def test_sdk_serializes_applied_targets(self):
        from cyberwave.mqtt import CyberwaveMQTTClient
        mqtt = Mock(connected=True, disconnect_count=0, topic_prefix="")
        mqtt._get_effective_source_type.return_value = "sim"
        link = Link(mqtt, secrets.token_hex(32), "runtime", "policy")
        mqtt.update_joints_state.side_effect = lambda *a, **kw: CyberwaveMQTTClient.update_joints_state(mqtt, *a, **kw)
        mqtt.publish.side_effect = lambda topic, message: link.guard_update(message)
        link.mirror(Mock(qpos=np.arange(13)), np.arange(6))
        message = mqtt.publish.call_args.args[1]
        self.assertEqual(message["applied_position_targets"]["_1"], 0)
        self.assertEqual(message["positions"]["_1"], 7)
        self.assertNotIn("target_positions", message)
