"""Contracts for the T3 Goal XY release ablations."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import torch

from partymimic.acp.planner import ContactActor
from partymimic.acp.post_reward import CONTROL_DT, PostReward, goal_progress, reference_advance
from partymimic.acp.v5 import V5Tracker
from scripts.dlc.prepare_acp_xy_sweep import CONFIG, ROOT, materialize


class Sweep(unittest.TestCase):
    def test_scripts(self):
        cfg = json.loads(CONFIG.read_text())
        def args(path):
            env = dict(os.environ, ACP_GOAL_PARENT="/test/last.pt", ACP_PLANNER_SUPERVISION="reference")
            output = subprocess.check_output(["bash", str(path), "--dry-run"], text=True, env=env)
            return shlex.split(output.splitlines()[-1])[2:], output
        with tempfile.TemporaryDirectory() as tmp:
            for name, row in cfg["groups"].items():
                job = materialize(cfg, name, Path(tmp) / name)
                stages = range(2 if row.get("shared_stage1") else 1, 4)
                if "shared_stage1" in row:
                    self.assertFalse((job/"stage1").exists())
                    self.assertIn(cfg["groups"]["G3"]["run"], (job/"shared_stage1").read_text())
                for s in stages:
                    actual, log = args(job/f"stage{s}"/"train.sh")
                    release = cfg["stages"][str(s)]
                    expected, _ = args(ROOT/release["script"])
                    expected.extend(["--acp_latent_dim", str(row["latent_dim"])])
                    library = row["stage1_library"] if s == 1 else "full"
                    if library != "full":
                        expected.extend(["--acp_stage1_subset", library])
                    if s == 2 and name == "G6":
                        expected.extend(["--acp_goal_progress_weight","1.0"])
                    if s == 2 and name == "G8":
                        expected.append("--acp_flat_reference_reward")
                    if s == 2 and name == "G9":
                        expected.extend(["--acp_flat_teacher_weight", "0.5"])
                    if s > 1 and name == "G7":
                        expected.append("--acp_forward_view")
                    if s == 3:
                        expected.extend(["--acp_terrain_goal", "final"])
                    self.assertEqual(expected, actual, (name, s))
                    self.assertIn("MOTION_DIR=" + cfg["libraries"][library]["path"] + "\n", log)
                    for key, value in (("acp_command", "goal_xy"), ("acp_terrain_goal", "final"),
                                       ("seed", "0"), ("num_envs", "4096"), ("iterations", str(release["iterations"]))):
                        flag = "--" + key
                        self.assertEqual(actual.count(flag), 1)
                        self.assertEqual(actual[actual.index(flag)+1], value)
                    self.assertNotIn("--velocity", actual)
                    self.assertNotIn("--depth", actual)
                    if s > 1:
                        self.assertEqual(actual[actual.index("--acp_cmd_weight")+1], "0")
                text = subprocess.check_output(["bash", str(job/"train.sh"), "--dry-run"], text=True)
                self.assertEqual(text.count("--acp_command goal_xy"), len(stages))
                for s in (2,3):
                    parent = (job/"shared_stage1").read_text().strip() if s==2 and "shared_stage1" in row else job/f"stage{s-1}"
                    self.assertIn(f"--init {parent}/train/last.pt", text)

    @torch.no_grad()
    def test_latent_transfer(self):
        for z in (32, 64, 128):
            source = V5Tracker(command_dim=2, svm=True, latent_dim=z).eval()
            settings = dict(acp_command="goal_xy", acp=True, robot="t3_27dof", acp_v5=True,
                            acp_dual_encoder=True, acp_svm_goal=True, hist=10)
            if z != 32:
                settings["acp_latent_dim"] = z
            ck = dict(args=settings, pi=source.state_dict())
            actor = ContactActor(2, latent_dim=z).eval().from_stage1(ck)
            x = torch.randn(7, 962)
            expected = source.dec(torch.cat((source.encode_contact(x), x[:, :870]), -1))
            torch.testing.assert_close(expected, actor(x), rtol=0, atol=0)
            self.assertEqual(source.enc[-1].out_features, z)
            with self.assertRaisesRegex(ValueError, "width"):
                ContactActor(2, latent_dim=32 if z != 32 else 64).from_stage1(ck)
            with self.assertRaisesRegex(ValueError, "command"):
                ContactActor(3, latent_dim=z).from_stage1(ck)

    def test_direction_stop_lag_and_gradient(self):
        before = torch.zeros(8,2)
        after = torch.tensor([[.016,0.], [0.,0.], [-.016,0.], [.01,0.], [0.,0.], [0.,0.], [1.,0.],[8.,0.]],
                             requires_grad=True)
        goal = torch.tensor([[1.,0.]]*8,requires_grad=True)
        ref = torch.zeros_like(after)
        ref[4,0],ref[5,0] = .4,.09
        advance = torch.tensor([1.,1.,1.,0.,1.,1.,1.,1.], requires_grad=True)
        r = goal_progress(before, after, goal, ref, advance)
        self.assertTrue(-1 <= r.min() and r.max() <= .75)
        self.assertTrue(r[0]>0 and r[2]<0 and r[4]<0 and r[7]<0)
        self.assertEqual(r[[1,3,5]].tolist(), [0.]*3)
        r.sum().backward()
        self.assertTrue(after.grad.isfinite().all() and after.grad[1,0] > 0)
        self.assertIsNone(goal.grad)
        self.assertIsNone(advance.grad)
        m = SimpleNamespace(root_p=torch.tensor([[0.,0.],[.5,0.],[100.,0.],[100.,0.]]),
                            goal_xy_w=torch.tensor([[1.,0.],[-2.,0.],[0.,0.],[1.,0.]]),
                            clip_end=torch.tensor([1,3]), clip_id=torch.tensor([0,0,1,1]))
        pace = reference_advance(m)
        self.assertTrue(.97 < pace[0] < 1.)
        self.assertEqual(pace[1:].tolist(), [0.]*3)

    @unittest.skipUnless(os.getenv("PM_ACP_FOUR_DIR"), "needs mixed reference files")
    def test_same_increment_for_simulation_and_imagination(self):
        from partymimic.acp.stage1 import Stage1
        from partymimic.dr import XiLayout
        from partymimic.kinematics import Kinematics
        from partymimic.mdp import MDP
        from partymimic.motion import MotionLib
        from partymimic.robot import get_robot
        path = Path(os.environ["PM_ACP_FOUR_DIR"])
        robot = get_robot("t3_27dof")
        kin = Kinematics(robot, "cpu")
        clips = [str(next(path.glob(p))) for p in ("stairs_up*.npz","mm__xy*.npz","sit_walk_turn.npz","box58*.npz")]
        m = MotionLib(clips, kin, "cpu", robot.load_motion)
        m.set_terrain(str(path))
        mdp = MDP(kin, m, torch.tensor(robot.default_joint_pos_list()), XiLayout(robot,"cpu").dim,
                  robot.sensing, proprio_only=True)
        task = Stage1(robot, mdp, 32, post_envs=16)
        task.variant, task.goals, task.stage, task.xy_goal = "l_body", None, 2, True
        layout = SimpleNamespace(slices={})
        base = PostReward(task,robot,layout)
        task.args = SimpleNamespace(acp_goal_progress_weight=1.)
        m.goal_xy_w = m.root_p[:,:2] + torch.tensor([1.,0.])
        reward = PostReward(task,robot,layout)
        reward.advance.fill_(1.)
        start = m.clip_start + 12
        f = torch.cat((start+1,start+2))
        initial = m.ref_state(start)
        state = m.ref_state(f)
        p = torch.cat([initial[0].clone(),initial[0].clone()])
        p[:,0] += torch.tensor([.01]*4 + [.021]*4)
        state = (p.requires_grad_(),*state[1:])
        # Changing the next goal cannot change the credit for the previous action.
        m.goal_xy_w[start+1,0] -= 2
        a = torch.zeros_like(state[4])
        xi = a.new_zeros(len(f),28)
        task.plan_world = a.new_ones(len(f),9,4)
        task.eta_obs = task.eta_rew = torch.tensor(1.)
        diff = goal_progress(torch.cat((initial[0],p[:4]))[:,:2],p[:,:2],m.goal_xy_w[f-1],
                             m.root_p[f,:2],reward.advance[f-1]) * CONTROL_DT
        self.assertTrue(diff[:4].min()>0 and diff[4:].max()<0)
        for imagined in (True, False):
            def run(r):
                if imagined:
                    return r.imagination(state,f,a,a,a,initial,xi,task.plan_world,None,None,a[:,:18])[0]
                task.plan_world = a.new_ones(4,9,4)
                return r.reward(tuple(t[:4] for t in state),f[:4],a[:4],a[:4],a[:4],initial,xi[:4],
                                measured=a[:4,:9],motor=(state[4][:4],state[5][:4],a[:4]))
            delta = run(reward)-run(base)
            torch.testing.assert_close(delta,diff[:len(delta)],atol=5e-7,rtol=1e-4)
            grad = torch.autograd.grad(delta.sum(),p,retain_graph=True)[0]
            self.assertTrue(grad.isfinite().all() and grad.abs().sum()>0)

    def test_forward_context_and_local_targets(self):
        from partymimic.acp.planner import Planner, HISTORY, CELLS
        from partymimic.acp.post import ReferenceReplay
        torch.manual_seed(5)
        base = ContactActor(2)
        wide = ContactActor(2, forward_view=True)
        wide.load_state_dict(base.state_dict(), strict=True)
        state = (torch.tensor([[0.,0.,.81]]*2),torch.eye(3).repeat(2,1,1))
        boxes = torch.tensor([[1.25,0.,.29,.21,.35,.29,0.],[1.25,0.,.20,.21,.35,.20,0.]])
        history = torch.zeros(2,10,87)
        cmd = torch.tensor([[.99,-.1]]*2)
        obs, h, f = base.sense(history, state, boxes, cmd)
        obs2, h2, x = wide.sense(history, state, boxes, cmd)
        torch.testing.assert_close(h,h2)
        torch.testing.assert_close(obs,obs2)
        torch.testing.assert_close(f,x[:,:HISTORY+2+CELLS])
        self.assertEqual(x.shape[1], HISTORY+2+25*11)
        torch.testing.assert_close(f[0],f[1])
        self.assertFalse(torch.equal(x[0], x[1]))
        model = Planner(2, forward_view=True)
        handle = SimpleNamespace(targets=lambda _: (torch.ones(2,9,3)*.2, torch.ones(2,9,dtype=torch.bool)))
        store = ReferenceReplay(2,x.shape[1],"cpu",0,4)
        store.record(x,state,handle,torch.zeros(2,dtype=torch.long),False)
        store.commit()
        sampled, target, valid = store.sample(12)
        self.assertEqual(sampled.shape, (12, x.shape[1]))
        self.assertTrue(valid.all())
        xyz, att, logits = model(x.requires_grad_())
        self.assertEqual(xyz.shape, (2, CELLS, 3))
        self.assertEqual(att.shape, (2, 9, CELLS))
        self.assertLessEqual(xyz[:,:,0].max(), .8)
        self.assertTrue((logits[0]-logits[1]).abs().max()>0)
        grad = torch.autograd.grad(logits.sum(),x)[0]
        self.assertTrue(grad.isfinite().all() and grad[:,-88:].abs().sum()>0)
        sum(model.loss(sampled, target, valid)).backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))

    def test_frozen_flat_teacher(self):
        from partymimic.acp.post import PostTask, flat_teacher_loss
        task = PostTask.__new__(PostTask)
        task.args = SimpleNamespace(acp_terrain_goal="final")
        task.variant = "l_body"
        task.stage,task.xy_goal,task.building_stage1,task.mixed = 2,True,False,False
        task.flat_teacher_weight = .5
        task.actor = ContactActor(2)
        task.planner = task.goal_critic = None
        wm,critic = torch.nn.Linear(1,1),torch.nn.Linear(1,1)
        settings = dict(acp_command="goal_xy", acp_terrain_goal="final", acp=True, robot="t3_27dof",
                        acp_v5=True, acp_dual_encoder=True, acp_svm_goal=True, hist=10)
        ck = dict(args=settings, pi=V5Tracker(command_dim=2,svm=True).state_dict(),
                  wm=wm.state_dict(),critic=critic.state_dict(),iteration=16000)
        rng = torch.random.get_rng_state()
        task.initialize(ck,wm,critic)
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        teacher = task.flat_teacher
        self.assertFalse(teacher.training)
        for student, original in zip(task.actor.parameters(), teacher.parameters()):
            self.assertFalse(original.requires_grad)
            self.assertNotEqual(original.data_ptr(), student.data_ptr())
            torch.testing.assert_close(student,original)
        x = torch.randn(4,962)
        intended = teacher(x).detach().requires_grad_()
        with torch.no_grad():
            task.actor.dec[-1].bias.add_(.15)
        act = task.actor(x)
        act.retain_grad()
        flat = torch.tensor([False,True,True,False])
        loss, stats = flat_teacher_loss(act,intended,flat)
        self.assertEqual(stats[-1],2)
        self.assertTrue(loss>0)
        self.assertFalse(stats.requires_grad)
        loss.backward()
        self.assertIsNone(intended.grad)
        self.assertTrue(act.grad[flat].abs().sum()>0)
        self.assertEqual(act.grad[~flat].abs().sum(),0.)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(task.actor.contact_encoder[0].weight.grad.abs().sum()>0)
        self.assertTrue(task.actor.dec[-1].bias.grad.abs().sum()>0)
        self.assertEqual(flat_teacher_loss(act,intended,torch.zeros_like(flat))[0],0.)
