"""PartyMimic training: collect -> fit the world model -> BPTT policy + critic update (SuperMimic, Algorithm A.1), with
the defaults set to the PartyMimic recipe (README, "Recipe")."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
import time

def startup_report(phase):
    if "PM_JOB_START" not in os.environ:
        return
    from torch._dynamo.utils import counters
    stats = {f"{group}.{k}": v for group in ("inductor", "aot_autograd")
             for k, v in counters[group].items() if "cache" in k}
    print(f"startup {phase} after {time.time()-float(os.environ['PM_JOB_START']):.1f}s {stats}", flush=True)


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ON = argparse.BooleanOptionalAction

parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=str, default="g1mj", help="robot package under partymimic/ (g1mj, rp1, g1, t3_27dof)")
parser.add_argument("--motion_dir", type=str, default=None, help="defaults to the robot's motion directory")
parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "run"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None, help="last.pt of a run to continue")
parser.add_argument("--init", type=str, default=None,
                    help="last.pt whose world model, policy and critic start this run (fine-tuning, e.g. on a few clips); "
                         "optimizers, learning-rate control and reset statistics start fresh")
parser.add_argument("--iterations", type=int, default=12000)
parser.add_argument("--ckpt_every", type=int, default=2000)
parser.add_argument("--ckpt_minutes", type=float, default=0.0, help="also checkpoint every n minutes of training wall-clock")
parser.add_argument("--max_hours", type=float, default=None, help="stop after this much training wall-clock")
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--pipeline", action="store_true",
                    help="two GPUs: collection and the world model on cuda:0, the policy and critic update on cuda:1, "
                         "side by side; the policy update reads the replay buffer and world model of the previous iteration")
# ---- simulator, replay, imagination ----
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--motion_format", "--motion-format", choices=("ordinary", "motion_matching"), default="ordinary",
                    help="Use realized trajectories or the forecast issued at each MM tick. Ordinary clips are supported.")
parser.add_argument("--goal_frames", type=int, default=10)
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--interface", type=str, default="joint", choices=("joint", "sparse5"),
                    help="reference interface of the policy (motion.INTERFACES): joint = root motion + joint positions / "
                         "velocities per goal frame; sparse5 = pelvis / head / wrist / ankle poses per goal frame and an "
                         "explicit keypoint-error block for the decoder, with --kp_skip and --kp_aux on by default")
parser.add_argument("--obs_err", type=str, default="none", choices=("none", "kp", "xy"),
                    help="joint interface: xy = heading-frame root position error throughout history. kp = sparse5's wrist / ankle / head error block against the current reference "
                         "frame as a decoder input (newest step only, as sparse5's); computed from the deployed inputs")
parser.add_argument("--wrist_kernel", type=float, default=0.5,
                    help="weight of an extra wrist position kernel in the tracking reward (0 = off)")
parser.add_argument("--wrist_std_mult", type=float, default=0.5,
                    help="--wrist_kernel: its std as this x the body position std (after --std_scale)")
parser.add_argument("--wrist_payload", type=float, default=2.0,
                    help="hidden payload randomization: up to this many kg at each wrist, once per env (0 = off)")
parser.add_argument("--payload_p0", type=float, default=0.25, help="--wrist_payload: share of envs without payload")
parser.add_argument("--motor_dr", action=ON, default=None,
                    help="per-episode PD and startup armature randomization (default: on for t3_27dof)")
parser.add_argument("--push_interval", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                    help="seconds between world-frame root velocity kicks (off by default)")
parser.add_argument("--push_velocity", type=float, nargs=6, default=None,
                    help="push half-ranges: vx vy vz wx wy wz (m/s and rad/s; six axes for T3, XY for other robots)")
parser.add_argument("--kp_skip", action=ON, default=None,
                    help="sparse5 (default on): reference-action skip on an estimated reference, a = kp2q(goal) / alpha + dec(...), "
                         "kp2q an MLP from the goal to q_ref(f+1) - q0 fit to the motion library before training, frozen")
parser.add_argument("--kp_hidden", type=str, default="1024,1024,512", help="--kp_skip: hidden widths of kp2q")
parser.add_argument("--kp_steps", type=int, default=20000, help="--kp_skip: Adam steps (batch 8192) of the kp2q fit")
parser.add_argument("--kp_aux", type=float, default=None,
                    help="sparse5 (default 1.0): weight of an auxiliary loss on the policy, a linear head on the reference latent "
                         "predicting the goal frames' joint positions (rad, mean squared error)")
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.0)
parser.add_argument("--act_lag", type=str, default=None,
                    help="min,max command lag in physics substeps (5 ms), drawn per control step and env in training "
                         "(default: 0,2 for T3, 1,4 for other robots; 0,0 = off)")
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
# ---- reward and resets ----
parser.add_argument("--std_scale", type=float, default=0.35,
                    help="training reward only: scale of the body / root position and orientation kernel widths "
                         "(evaluation keeps SuperMimic's reward)")
parser.add_argument("--contact_reward", type=float, default=0.25,
                    help="weight of the contact-matching / anti-slip reward term in imagination (evaluation reward unchanged)")
parser.add_argument("--passive_door", action="store_true", help="T3 flat + push door with an unactuated spring hinge")
parser.add_argument("--depth_goal_xy", action="store_true", help="Use a two-component local goal in the flat visual policy")
parser.add_argument("--depth_zero_terrain", action="store_true", help="Zero CNN and WM/critic probe inputs for a flat-only control run")
parser.add_argument("--depth_flat_only", action="store_true", help="Load only explicit flat clips from a depth dataset")
parser.add_argument("--uniform_bins", action="store_true", help="Uniform global draws over all bins with a legal transition")
parser.add_argument("--fail_reset", type=float, default=0.3,
                    help="share of resets sampled one bin before recent termination points (anti-forgetting of hard clips)")
parser.add_argument("--div_k", type=int, default=24,
                    help="reset sampling: the uniform share by motion diversity, k-means clusters of the bins' motion "
                         "features with mass ~ (bins in the cluster)^--div_tau (0 = by duration)")
parser.add_argument("--div_tau", type=float, default=0.0)
# ---- adaptive clip allocation (off by default)
parser.add_argument("--reset_alloc", type=str, default="none", choices=("none", "lp"),
                    help="lp: a share --alloc_lambda of the reset distribution follows the cluster allocation of spot.Cover "
                         "(the deficit of each motion cluster x its --motion_prior score)")
parser.add_argument("--start_alloc", type=str, default="none", choices=("none", "lp"),
                    help="lp: imagination starts re-weighted to the reset shares (target share / data share per group)")
parser.add_argument("--alloc_lambda", type=float, default=0.5)
parser.add_argument("--alloc_last", type=int, default=0, choices=(0, 1),
                    help="1: the adaptive share is mixed in after the release distribution and --fail_reset instead of "
                         "replacing its return-prioritized part")
parser.add_argument("--alloc_seg", type=int, default=16, help="allocation groups: clip segments of at most this many bins")
parser.add_argument("--motion_prior", type=str, default="",
                    help="per-clip motion features (tools/motion_prior.py): feasibility and root angular speed of each clip")
parser.add_argument("--cover_clusters", type=int, default=128, help="k-means clusters of the clips (allocation units)")
parser.add_argument("--cover_m", type=int, default=8, help="clusters sharing the adaptive share")
parser.add_argument("--cover_cap", type=float, default=0.2, help="cap per cluster, share of the adaptive part")
parser.add_argument("--cover_maint", type=float, default=0.5, help="kept share, times the decaying peak share")
parser.add_argument("--cover_decay", type=float, default=0.995, help="peak share decay per period (250 iterations)")
parser.add_argument("--cover_win", type=int, default=3000,
                    help="a cluster that held share this many iterations without beating the library's progress loses it")
parser.add_argument("--cover_start", type=int, default=0, help="first allocation")
parser.add_argument("--cover_prior", type=int, default=1, choices=(0, 1),
                    help="1 = feasible x angular-speed score of --motion_prior, 0 = feasible only")
# ---- long-training stability (all off by default)
parser.add_argument("--v_clip", type=float, default=10.0,
                    help="clip of the critic's value to [-c, c] wherever it is used (bootstrap, GAE targets, critic loss, "
                         "SIL baseline): no gradient beyond the largest return; 0 = off (the largest return is 0.1 / (1 - gamma) = 10)")
parser.add_argument("--v_clip_raw", action=ON, default=True,
                    help="with --v_clip, as official SuperMimic: the GAE targets are computed from the unclipped value "
                         "and then clipped, and the critic loss is on the unclipped output, so an output beyond the "
                         "clip is still pulled back (the bootstrap and the other uses stay clipped)")
parser.add_argument("--wm_guard", type=float, default=5.0,
                    help="skip a world-model update whose loss exceeds this x its running mean (0 = off)")
parser.add_argument("--v_guard", type=float, default=5.0,
                    help="skip a critic minibatch step whose loss exceeds this x its running mean (0 = off)")
parser.add_argument("--ckpt_at", type=str, default="",
                    help="comma-separated iterations with an extra policy checkpoint (evaluation along a long run)")
parser.add_argument("--ref_enc", type=str, default="mlp", choices=("mlp", "xattn"),
                    help="motion encoder: mlp = enc(goal); xattn = dynamics-conditioned cross-attention, a causal "
                         "Transformer over the observation history queries the goal frames (RGMT)")
parser.add_argument("--xattn_dim", type=int, default=128)
parser.add_argument("--xattn_heads", type=int, default=4)
# ---- world model ----
parser.add_argument("--wm_hidden", type=str, default="1024,1024,1024", help="world-model MLP widths")
parser.add_argument("--wm_structured", action=ON, default=True,
                    help="semi-implicit world model: velocity increments + position corrections on top of the trapezoidal drift")
parser.add_argument("--wm_mirror", type=float, default=0.5,
                    help="share of each world-model batch replaced by its left-right mirror image (physical symmetry; 0 = off)")
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_batches", type=int, default=5)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--wm_opt", type=str, default="muon", choices=["adam", "muon"],
                    help="world-model optimizer: muon = Muon on the hidden weight matrices of the MLP, Adam elsewhere")
parser.add_argument("--wm_only_iters", type=int, default=0, help="world-model-only iterations at the start")
# ---- policy ----
parser.add_argument("--enc_hidden", type=str, default="2048,1024,512,256", help="motion-encoder MLP widths")
parser.add_argument("--dec_hidden", type=str, default="2048,1024,512,256", help="shared-decoder MLP widths")
parser.add_argument("--depth", action="store_true", help="T3 Hip50 D435 + commands, shared motor decoder")
parser.add_argument("--depth_cnn", action="store_true", help="T3 TerrainProbe and delayed self-occluded D435 CNN")
parser.add_argument("--pi_chunks",type=int,default=1,help="Accumulate equal rollout microbatches per policy update")
parser.add_argument("--depth_terrain_cmd", action="store_true", help="Append flat=0 or stairs=1 to the visual command")
parser.add_argument("--depth_resolution", choices=("32x18", "87x58", "48x32"), default="32x18",
                    help="Hip50 optical depth image width x height, with the same field of view")
parser.add_argument("--depth_flat_init", help="Initialize depth mode with a full flat velocity policy")
parser.add_argument("--depth_wm_init", help="Initialize depth mode with a T3 terrain world model")
parser.add_argument("--depth_flat_teacher", help="Optional frozen velocity actor for flat replay starts only")
parser.add_argument("--depth_distill_weight", type=float, help="Flat action loss weight with --depth_flat_teacher (default 1.5)")
parser.add_argument("--velocity", action="store_true",
                    help="T3 flat ground: jointly train motion and velocity encoders with one proprioceptive decoder")
parser.add_argument("--velocity_align", type=float, default=0.1,
                    help="weight of the velocity encoder's per-step latent alignment loss")
parser.add_argument("--pi_ref_skip", action=ON, default=None,
                    help="reference-action skip connection, a = (q_ref(f+1) - q0) / alpha + network output")
parser.add_argument("--pi_batch", type=int, default=2048)
parser.add_argument("--pi_opt", type=str, default="muon", choices=["adam", "muon"],
                    help="policy optimizer: muon = Muon (Jordan et al. 2024) on the weight matrices of the encoder and "
                         "decoder at Adam's update RMS (same lr), Adam on vectors")
parser.add_argument("--pi_muon_io", action=ON, default=True,
                    help="--pi_opt muon on the first and last Linear of the policy MLPs too (else Adam there)")
parser.add_argument("--muon_wd", type=float, default=0.1,
                    help="decoupled weight decay on Muon groups (torch.optim.Muon default; 0 disables)")
parser.add_argument("--pi_beta1", type=float, default=0.9, help="Adam beta1 of the policy")
parser.add_argument("--pi_clip_value", type=float, default=0.1, help="element-wise policy gradient clip after the norm clip (<= 0: off)")
parser.add_argument("--pi_ema", type=float, default=0.995,
                    help="Polyak average of the policy weights (decay per update); checkpoints store the average as 'pi'")
parser.add_argument("--sil", type=float, default=1.0,
                    help="weight of self-imitation at the imagination starts: regress the policy action onto the "
                         "recorded (noisy) action where its recorded return G exceeds V(s_0), weighted by the advantage "
                         "(0 = off)")
parser.add_argument("--sil_wmax", type=float, default=5.0, help="--sil: cap of the advantage weight (mean |A| units)")
# ---- critic ----
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--v_gcons", type=float, default=0.5,
                    help="critic: weight of the value-gradient consistency loss, grad_s V(S_k) fit to the BPTT gradient of "
                         "the imagined return from S_k (k = 1..H-1, per-coordinate one-step-change scales; 0 = off)")
parser.add_argument("--gc_den_floor", type=float, default=0.0,
                    help="--v_gcons: after --gc_den_ref_it, floor of the relative error's denominator (the mean squared "
                         "target gradient) at this fraction of its average before (0 = off): once the policy has converged "
                         "the targets shrink and the relative error weighs their noise ever more")
parser.add_argument("--gc_den_ref_it", type=int, default=12000,
                    help="--gc_den_floor: iterations over which the reference denominator is averaged (then frozen)")
parser.add_argument("--v_gcons_n", type=int, default=4096, help="--v_gcons: states per critic minibatch")
parser.add_argument("--v_gcons_epochs", type=int, default=1, help="--v_gcons: in the minibatches of the first this many epochs")
# ---- learning rates ----
parser.add_argument("--lr", type=float, default=4e-4)
parser.add_argument("--lr_decay_iters", type=int, default=250_000, help="cosine decay of every learning rate (-1: constant)")
parser.add_argument("--pi_lr_mult", type=float, default=4.0,
                    help="policy learning rate = --lr x this (world model and critic keep --lr)")
parser.add_argument("--lr_decay_ret", type=float, default=0.75,
                    help="progress-triggered decay of --pi_lr_mult (0 = off): once the logged training return (ep_ret_norm) "
                         "reaches this, the policy LR multiplier ramps linearly to 1 over --lr_decay_len iterations")
parser.add_argument("--lr_decay_len", type=int, default=300)
parser.add_argument("--lr_decay_by", type=int, default=1400,
                    help="with --lr_decay_ret: start the decay at this iteration at the latest, also if the training return "
                         "has not reached --lr_decay_ret (0 = no deadline)")
parser.add_argument("--terrain", action="store_true",
                    help="static box terrain of the clips (<motion_dir>/terrain.json, partymimic.terrain): placed in the "
                         "simulator, seen by the world model and critic as a height scan (not by the policy); built by "
                         "partymimic.terrain_infer when missing, which also moves the clips failing its check out of the library")
parser.add_argument("--terrain_soft", type=float, default=0.0,
                    help="edge width (m) of the boxes in the height scan (sigmoid edges: gradients of the scan in x, y "
                         "and heading through the world model); 0: hard edges. Contacts and rewards use the hard boxes")
parser.add_argument("--stair_split", action="store_true",
                    help="Split the terrain half evenly between single boxes and stair flights")
parser.add_argument("--terrain_flat_split", action="store_true",
                    help="pin half the environments to flat clips and half to terrain clips; reset components are "
                         "normalized within each pool; replay minibatches remain uniformly sampled")
parser.add_argument("--soma_dir", help="SOMA NPZ directory used as a separate flat pool for T3")
parser.add_argument("--soma_envs", type=int, default=0, help="flat environments for --soma_dir or embedded soma__ clips in an MM dataset")
parser.add_argument("--acp", action="store_true", help="T3 ACP, flat, box and stair clips")
parser.add_argument("--acp_v5", action="store_true", help="Use the V5-sized dual-encoder ACP actor")
parser.add_argument("--acp_svm_goal", action="store_true")
parser.add_argument("--acp_v5_ref_contacts", action="store_true", help="Add nine ACP next-contact positions to the V5 reference encoder")
parser.add_argument("--acp_paper_reward", action="store_true", help="Use ACP Table 3 Stage 1 rewards")
parser.add_argument("--acp_hybrid_reward", action="store_true", help="G: PartyMimic FK + ACP support and foot slip")
parser.add_argument("--acp_label_weight", type=float, default=5.)
parser.add_argument("--acp_surface_support", action="store_true")
parser.add_argument("--acp_episode_csi", action="store_true")
parser.add_argument("--acp_dual_encoder", action="store_true", help="Jointly train ACP reference and contact encoders")
parser.add_argument("--acp_latent_weight", type=float, default=0.1, help="ACP dual-encoder latent loss coefficient")
parser.add_argument("--acp_latent_dim", type=int, choices=(32, 64, 128), default=argparse.SUPPRESS,
                    help="Shared Goal XY L encoder output width, preserved through all contact stages")
parser.add_argument("--acp_obstacle_only", action="store_true")
parser.add_argument("--acp_forward_starts", action="store_true")
parser.add_argument("--acp_right_foot_start", action="store_true")
parser.add_argument("--acp_all_flat_starts", action="store_true")
parser.add_argument("--acp_flat_no_contact", action="store_true", default=argparse.SUPPRESS,
                    help="Stage 1 XY: mask flat contact plans and contact-dependent reward terms")
parser.add_argument("--acp_stage1_subset", choices=("no_box", "flat_sit", "flat_only"), default=argparse.SUPPRESS,
                    help="Stage 1 only: require an explicitly filtered Goal XY motion library")
parser.add_argument("--acp_dagger", choices=("only", "rl"), default=argparse.SUPPRESS,
                    help="Separate reference MBRL teacher and contact student (DAgger only or DAgger plus MBRL)")
parser.add_argument("--acp_dagger_weight", type=float, default=argparse.SUPPRESS)
parser.add_argument("--acp_dagger_steps", type=int, default=argparse.SUPPRESS)
parser.add_argument("--acp_future_weight", type=float, default=0.,
                    help="Train a future-kinematics readout on the single Stage 1 XY contact tracker")
parser.add_argument("--acp_command", choices=("velocity", "goal_xy"), default=argparse.SUPPRESS,
                    help="One ACP command mode. Defaults to the original three-axis velocity command.")
parser.add_argument("--acp_terrain_goal", choices=("lookahead", "final"), default=argparse.SUPPRESS,
                    help="XY terrain goal: sample 25-75 frames ahead (default) or use the final root XY")
post_training = any(arg.split("=")[0] == "--acp_stage" for arg in sys.argv[1:])
if post_training or "--help" in sys.argv:
    from partymimic.acp.options import add_options, validate
    add_options(parser)
args = parser.parse_args()
if hasattr(args, "acp_command") and (not args.acp or sum(
        arg.partition("=")[0] == "--acp_command" for arg in sys.argv[1:]) != 1):
    parser.error("Specify --acp_command exactly once with --acp")
xy_goal = getattr(args, "acp_command", "velocity") == "goal_xy"
if hasattr(args, "acp_latent_dim") and not (xy_goal and args.acp_v5 and (post_training or args.acp_svm_goal)):
    parser.error("--acp_latent_dim requires an L-style XY tracker")
acp_flat_only = getattr(args, "acp_stage1_subset", None) == "flat_only"
if acp_flat_only and (not getattr(args, "acp_flat_no_contact", False) or not args.terrain
                      or args.terrain_flat_split or args.acp_episode_csi):
    parser.error("Flat-only requires empty flat plans, explicit terrain and no split or CSI")
if hasattr(args, "acp_stage1_subset") and not (
        xy_goal and args.acp_svm_goal and (args.acp_episode_csi or acp_flat_only) and not post_training):
    parser.error("--acp_stage1_subset requires a Stage 1 L-style XY tracker with episode CSI")
if getattr(args, "acp_flat_no_contact", False) and not (
        xy_goal and (
            (not post_training and args.acp_dual_encoder and args.acp_svm_goal and args.acp_hybrid_reward)
            or (post_training and args.acp_stage == 2 and getattr(args, "acp_stage2_variant", None) == "l_body"
                and getattr(args, "acp_planner_supervision", "reference") == "reference"
                and not getattr(args, "acp_h_study", None)))):
    parser.error("--acp_flat_no_contact requires G10 Stage 1 or Stage 2 XY l_body with reference labels")
dagger_mode = getattr(args, "acp_dagger", None)
if dagger_mode:
    if not (args.acp and not post_training and not args.acp_dual_encoder and not args.acp_v5
            and args.acp_hybrid_reward and xy_goal and args.acp_latent_weight == 0 and not args.acp_future_weight
            and args.goal_frames == 10):
        parser.error("DAgger requires direct Stage 1 XY policies, hybrid reward, ten goals, no latent or future loss")
    args.acp_dagger_weight = getattr(args, "acp_dagger_weight", .1)
    args.acp_dagger_steps = getattr(args, "acp_dagger_steps", 64)
    if not math.isfinite(args.acp_dagger_weight) or args.acp_dagger_weight <= 0 or args.acp_dagger_steps < 1:
        parser.error("DAgger requires a positive finite action loss weight and positive replay length")
elif hasattr(args, "acp_dagger_weight") or hasattr(args, "acp_dagger_steps"):
    parser.error("DAgger options require --acp_dagger")
single_tracker = args.acp and not (post_training or args.acp_v5 or args.acp_dual_encoder)
if not math.isfinite(args.acp_future_weight) or args.acp_future_weight < 0:
    parser.error("--acp_future_weight must be finite and nonnegative")
if args.acp_future_weight and not (single_tracker and xy_goal and args.goal_frames == 10):
    parser.error("Future motion prediction requires Stage 1 single contact tracker, XY, and ten goal frames")
terrain_goal = getattr(args, "acp_terrain_goal", "lookahead")
if hasattr(args, "acp_terrain_goal") and (not xy_goal or sum(
        arg.partition("=")[0] == "--acp_terrain_goal" for arg in sys.argv[1:]) != 1):
    parser.error("Specify --acp_terrain_goal only once and only with --acp_command goal_xy")
if xy_goal:
    from partymimic.acp.commands import load_xy, reference_command
    if not ((single_tracker or (args.acp_v5 and (post_training or args.acp_svm_goal))) and args.terrain
            and not getattr(args, "acp_cmd_weight", 0)
            and getattr(args, "acp_stage2_variant", None) in (None, "l_body")):
        parser.error("XY requires the single ACP tracker, ACP L or post-training without velocity tracking or A/B/C ablations")
if post_training:
    validate(parser, args)
if args.acp_obstacle_only and not (
    args.acp and xy_goal and args.terrain and not args.terrain_flat_split
    and not getattr(args, "acp_stage1_subset", None) and args.num_envs % 16 == 0
    and not args.acp_forward_starts
    and (not post_training or (args.acp_stage == 2 and args.acp_planner_supervision == "reference"
                              and not getattr(args, "acp_h_study", None)))
):
    parser.error("--acp_obstacle_only requires ACP Goal XY Stage 1 or reference-supervised Stage 2")
if args.acp_all_flat_starts and not args.acp_right_foot_start:
    parser.error("--acp_all_flat_starts requires --acp_right_foot_start")
if args.acp_right_foot_start and not args.acp_forward_starts:
    parser.error("--acp_right_foot_start requires --acp_forward_starts")
if args.acp_forward_starts and (post_training or not (getattr(args, "acp_flat_no_contact", False)
        and args.acp_episode_csi and args.terrain_flat_split and xy_goal)):
    parser.error("--acp_forward_starts requires G10 Stage 1 with flat/terrain CSI")
post = None
h_study = getattr(args, "acp_h_study", None)
planner_only = h_study in ("H2", "H6")
stage3 = post_training and args.acp_stage == 3
if args.acp_svm_goal and (not args.acp_v5 or args.acp_v5_ref_contacts or args.goal_frames != 10):
    parser.error("SVM goals require V5 with ten frames and no reference contacts")
if args.acp_v5_ref_contacts and not args.acp_v5:
    parser.error("--acp_v5_ref_contacts requires --acp_v5")
if args.acp_v5 and not post_training:
    if (not args.acp_dual_encoder or args.ref_enc != "mlp" or args.goal_frames != 10
            or args.enc_hidden != "2048,1024,512,256" or args.dec_hidden != args.enc_hidden):
        parser.error("V5 ACP requires dual encoders, a ten-frame goal, and the V5 layer sizes")
    if args.acp_hybrid_reward:
        if (args.std_scale, args.wrist_kernel, args.contact_reward, args.acp_label_weight) != (.35, 0., 0., 2.5):
            parser.error("Use G's tracking scale, wrist, and support coefficients with the hybrid reward")
    elif (args.acp_paper_reward or
          (args.std_scale, args.wrist_kernel, args.wrist_std_mult, args.contact_reward, args.v_clip) != (.5, .5, .5, .25, 10.)):
        parser.error("Use the H recipe for the V5 tracking, contact and wrist kernels")
if args.acp_hybrid_reward and not (args.acp_paper_reward and args.acp_surface_support and args.std_scale > 0 and args.wrist_kernel == 0):
    parser.error("Hybrid requires the ACP paper support pipeline, surface support, positive std_scale and wrist_kernel 0")
if args.acp_dual_encoder and (not args.acp or args.num_envs % 8):
    parser.error("--acp_dual_encoder requires --acp and a multiple of eight environments")
if not math.isfinite(args.acp_latent_weight) or args.acp_latent_weight < 0:
    parser.error("--acp_latent_weight must be finite and nonnegative")
if not 0 <= args.acp_label_weight <= 5 or ((args.acp_label_weight != 5 or args.acp_surface_support)
                                            and not args.acp_paper_reward):
    parser.error("ACP label weight (0..5) and surface support require --acp_paper_reward")
if args.acp_episode_csi and (not args.acp or args.num_envs % 4):
    parser.error("Per-episode CSI requires --acp and a multiple of four environments")
if args.acp_paper_reward and not args.acp:
    parser.error("--acp_paper_reward requires --acp")
if args.acp:
    if (args.robot != "t3_27dof" or (not (args.terrain_flat_split or acp_flat_only or args.acp_obstacle_only)) or args.hist != (10 if args.acp_v5 else 5) or args.velocity
            or args.depth or args.pipeline or args.soma_envs or args.interface != "joint" or args.obs_err != "none"
            or args.motion_format != "ordinary" or args.v_gcons or args.sil or args.wm_mirror
            or args.pi_ref_skip or (args.contact_reward and not args.acp_v5) or args.fail_reset or args.div_k):
        parser.error("ACP needs the T3 contact tracker configuration in configs/dlc/t3_acp_stage1.sh")
    args.pi_ref_skip = False
if args.motion_format == "motion_matching" and not 1 <= args.goal_frames <= 10:
    parser.error("motion_matching requires 1..10 goal frames")
is_t3 = args.robot == "t3_27dof"
if args.stair_split and (not args.terrain_flat_split or not args.depth_cnn or args.num_envs % 8 or args.soma_envs):
    parser.error("--stair_split requires --terrain_flat_split --depth_cnn, a multiple of 8 environments and no SOMA")
if args.depth_cnn:
    if not args.depth or args.depth_resolution not in ("87x58", "48x32") or args.hist < 5 or args.depth_terrain_cmd:
        parser.error("--depth_cnn requires --depth --depth_resolution 87x58 or 48x32, history >= 5 and three commands")
    if args.depth_flat_init or args.depth_wm_init or args.init or args.depth_flat_teacher:
        parser.error("CNN/probe training starts fresh or resumes a matching checkpoint")
if args.pi_chunks < 1 or (args.pi_chunks > 1 and args.pi_batch % (2 * args.pi_chunks)):
    parser.error("Expected an even policy batch per chunk")
if args.pi_chunks > 1 and (not (args.depth_cnn or args.acp) or args.v_gcons or args.sil):
    parser.error("Chunked rollouts require --depth_cnn or --acp with --v_gcons 0 --sil 0")
if args.passive_door and (not args.depth_cnn or not args.terrain_flat_split or args.soma_envs or args.stair_split
                          or args.v_gcons or args.sil or args.wm_window < 2):
    parser.error("--passive_door requires the depth CNN split recipe without SIL, gradient consistency, stairs or SOMA")
if args.depth_goal_xy and not (args.depth_cnn and args.depth_flat_only and args.depth_zero_terrain
                               and not (args.acp or args.depth_flat_teacher or args.depth_terrain_cmd)):
    parser.error("--depth_goal_xy requires the flat zero-terrain CNN recipe")
if args.depth_zero_terrain and not (args.depth_cnn and args.depth_flat_only):
    parser.error("--depth_zero_terrain requires --depth_cnn --depth_flat_only")
if args.depth_flat_only and not (args.depth and args.uniform_bins and args.terrain):
    parser.error("--depth_flat_only requires --depth --uniform_bins --terrain")
if args.uniform_bins:
    if args.terrain_flat_split or args.soma_envs or args.reset_alloc != "none" or args.start_alloc != "none":
        parser.error("--uniform_bins requires no fixed pools or adaptive allocation")
    args.div_k = 0
    args.fail_reset = 0.0
terrain_stats = args.terrain_flat_split or (args.uniform_bins and args.terrain)
if args.depth_terrain_cmd and not args.depth:
    parser.error("--depth_terrain_cmd requires --depth")
if not args.depth and args.depth_resolution != "32x18":
    parser.error("--depth_resolution requires --depth")
if args.depth:
    if args.motion_format != "ordinary":
        parser.error("--depth uses a single finalized trajectory, not per-tick forecasts")
    if not terrain_stats or args.num_envs % 4 or args.hist < 2 or args.soma_envs or args.soma_dir:
        parser.error("--depth requires --terrain with --terrain_flat_split or --uniform_bins, N divisible by 4, hist >= 2, no SOMA")
    args.velocity = True
if (args.depth_flat_init or args.depth_wm_init) and (not args.depth or args.init or args.resume):
    parser.error("Depth initialization requires --depth and no --init/--resume")
if args.depth_flat_teacher:
    if not args.depth:
        parser.error("--depth_flat_teacher requires --depth")
    if args.depth_distill_weight is None:
        args.depth_distill_weight = 1.5
    if not math.isfinite(args.depth_distill_weight) or args.depth_distill_weight <= 0:
        parser.error("--depth_distill_weight must be finite and positive")
elif args.depth_distill_weight is not None:
    parser.error("--depth_distill_weight requires --depth_flat_teacher")
if args.pi_ref_skip is None:
    args.pi_ref_skip = not args.velocity
if args.velocity:
    if not is_t3 or (args.terrain and not args.depth) or args.interface != "joint" or args.obs_err != "none" or args.ref_enc != "mlp" or args.pi_ref_skip:
        parser.error("--velocity requires flat t3_27dof, joint, obs_err=none, MLP and --no-pi_ref_skip")
    if any(n < 2 or n % 2 for n in (args.num_envs, args.pi_batch)) or args.pipeline:
        parser.error("--velocity requires one GPU and positive even --num_envs and --pi_batch")
    if not math.isfinite(args.velocity_align) or args.velocity_align < 0:
        parser.error("--velocity_align must be finite and nonnegative")
if args.motor_dr is None:
    args.motor_dr = is_t3
if args.push_velocity is None:
    args.push_velocity = (0.5, 0.5, 0.2, 0.52, 0.52, 0.78) if is_t3 else (0.5, 0.5, 0.0, 0.0, 0.0, 0.0)
if args.act_lag is None:
    args.act_lag = "0,2" if is_t3 else "1,4"
if terrain_stats:
    if not args.terrain or args.num_envs < 2 or args.num_envs % 2:
        parser.error("--terrain_flat_split requires --terrain and a positive even --num_envs")
    if args.reset_alloc != "none" or args.start_alloc != "none":
        parser.error("--terrain_flat_split currently requires --reset_alloc none --start_alloc none")
    if not os.path.isfile(os.path.join(args.motion_dir or REPO, "terrain.json")):
        parser.error("--terrain_flat_split requires --motion_dir with an existing explicit terrain.json")
if args.soma_dir or args.soma_envs:
    if not (is_t3 and args.terrain_flat_split and 0 < args.soma_envs <= args.num_envs // 2):
        parser.error("SOMA requires T3, --terrain_flat_split and 0 < --soma_envs <= num_envs/2")
    if not args.soma_dir and args.motion_format != "motion_matching":
        parser.error("Embedded soma__ clips require --motion_format motion_matching or supply --soma_dir")
if args.kp_skip is None:
    args.kp_skip = args.interface == "sparse5"
if args.kp_aux is None:
    args.kp_aux = 1.0 if args.interface == "sparse5" else 0.0
assert args.interface == "sparse5" or not (args.kp_skip or args.kp_aux > 0), "--kp_skip / --kp_aux: --interface sparse5 only"
assert not (args.resume and args.init), "--resume or --init"
args.v_clip_raw = args.v_clip_raw and args.v_clip > 0  # --v_clip 0 turns both off

import torch
import torch.nn as nn

from partymimic.buffer import ReplayBuffer
from partymimic.dr import XiLayout
from partymimic.env import PHYSICS_DT, TrackingSim, make_sim
from partymimic.kinematics import Kinematics
from partymimic.mdp import MDP, RewardCfg, inv_dim, unflatten_state
from partymimic.motion import CONTROL_DT, MotionLib
import partymimic.networks as networks
import partymimic.rotations as rotations
from partymimic.networks import Critic, Policy, WorldModel, check_pruned, policy_kwargs
from partymimic.mirror import Mirror
from partymimic.objective import actor_objective
from partymimic.mdp import flatten_state
from partymimic.robot import get_robot
from partymimic.sensing import ObsPipeline
import partymimic.terrain as terrain

terrain.enabled = args.terrain
terrain.passive_door = args.passive_door
terrain.zero_terrain = args.depth_zero_terrain
terrain.SOFT = args.terrain_soft

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
dev = "cuda:0"
ldev = "cuda:1" if args.pipeline else dev  # the policy learner's GPU
os.makedirs(args.log_dir, exist_ok=True)
json.dump(vars(args), open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)

robot = get_robot(args.robot)
if args.depth_cnn or args.acp:
    robot = dataclasses.replace(robot, njmax=600, nconmax=320)
if args.motor_dr:
    from partymimic.dr import with_motor_dr
    robot = with_motor_dr(robot)
if args.push_interval is not None:
    if not (0 < args.push_interval[0] <= args.push_interval[1]) or any(x < 0 or not math.isfinite(x) for x in args.push_velocity):
        raise ValueError("Push requires finite nonnegative velocity ranges and 0 < min_interval <= max_interval")
    if not all(math.isfinite(x) for x in args.push_interval):
        raise ValueError("Push interval must be finite")
    robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, push_interval_s=tuple(args.push_interval),
                                                              push_velocity=tuple(args.push_velocity)))
if args.wrist_payload > 0:
    robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, wrist_payload=args.wrist_payload,
                                                              payload_p0=args.payload_p0))
J = robot.num_joints
kin = Kinematics(robot, dev)
if args.terrain and not os.path.exists(os.path.join(args.motion_dir or robot.motion_dir, "terrain.json")):
    from partymimic.terrain_infer import build as build_terrain

    print("terrain_infer:", json.dumps(build_terrain(args.motion_dir or robot.motion_dir, args.robot)), flush=True)
startup_report("loading motion")
if args.soma_dir:
    from pathlib import Path

    boxes = json.loads(Path(args.motion_dir, "terrain.json").read_text())
    mixed = sorted(Path(args.motion_dir).glob(robot.motion_glob))
    soma = sorted(Path(args.soma_dir).glob(robot.motion_glob))
    if not soma or {p.stem for p in mixed} != set(boxes) or any(p.stem in boxes for p in soma):
        raise ValueError("Empty SOMA library, incomplete terrain metadata or duplicate source names")
    if args.soma_envs == args.num_envs // 2:
        mixed = [p for p in mixed if boxes[p.stem]]
    motion = MotionLib([str(p) for p in mixed + soma], kin, dev, robot.load_motion, args.motion_format)
    motion.clip_soma = torch.arange(len(motion.names), device=dev) >= len(mixed)
elif args.depth_flat_only:
    from pathlib import Path
    root = Path(args.motion_dir)
    boxes = json.loads((root / "terrain.json").read_text())
    files = sorted(root.glob(robot.motion_glob))
    if {p.stem for p in files} != set(boxes):
        raise ValueError("Missing or extra terrain entries")
    flat_files = [str(p) for p in files if boxes[p.stem] == []]
    if not flat_files:
        raise ValueError("No explicit flat clips")
    motion = MotionLib(flat_files, kin, dev, robot.load_motion, args.motion_format)
    print(f"Flat-only training: {len(motion.names)} clips, {motion.num_frames} frames", flush=True)
else:
    motion = MotionLib.from_dir(args.motion_dir or robot.motion_dir, robot, kin, dev, args.motion_format)
    if args.soma_envs:
        motion.clip_soma = torch.tensor([n.startswith("soma__") for n in motion.names], device=dev)
        if not motion.clip_soma.any():
            raise ValueError("No embedded soma__ clips found. Supply --soma_dir for a separate SOMA pool.")
motion.set_interface(args.interface, robot.tracked_bodies, args.obs_err)
if (args.acp or args.velocity) and not (xy_goal or args.depth_goal_xy):
    motion.load_velocity_commands(args.motion_dir or robot.motion_dir)
    if int(motion.clip_len.min()) <= args.horizon:
        raise ValueError("--velocity clips must exceed --horizon")
    if args.velocity:
        print(f"velocity: {motion.num_frames} commands, {args.num_envs//2} tracker + {args.num_envs//2} velocity, "
          f"alignment={args.velocity_align}", flush=True)
if args.terrain:
    print(f"terrain: {motion.set_terrain(args.motion_dir or robot.motion_dir)} of {len(motion.names)} clips", flush=True)
    if xy_goal or args.depth_goal_xy:
        from partymimic.acp.commands import load_xy
        load_xy(motion, args.motion_dir or robot.motion_dir, args.seed, terrain_goal=terrain_goal,
                keep_valid=h_study is not None or args.acp_forward_starts)
        print(f"ACP goal_xy: {motion.num_frames} world XY targets, terrain={terrain_goal}", flush=True)
    if terrain_stats:
        with open(os.path.join(args.motion_dir, "terrain.json")) as stream:
            explicit_names = json.load(stream)
        # SOMA clips have no terrain by definition. Only the mixed source supplies boxes.
        required = motion.names[:len(mixed)] if args.soma_dir else motion.names
        if not set(required).issubset(explicit_names):
            raise ValueError("--terrain_flat_split requires an explicit terrain entry for every loaded clip")
if args.depth_flat_only and motion.clip_has_terrain.any():
    raise ValueError("Unexpected terrain in flat-only run")
if args.depth:
    from partymimic.depth import terrain_commands
    if args.depth_goal_xy:
        from partymimic.acp.commands import encode_xy

        def depth_control(state, frame):
            return encode_xy(state, motion.goal_xy_w[frame], .3)
    else:
        depth_commands = motion.velocity_command
        if args.depth_terrain_cmd:
            depth_commands = terrain_commands(depth_commands, motion.clip_id, motion.clip_has_terrain)

        def depth_control(state, frame):
            return depth_commands[frame]
if args.depth_cnn:
    from partymimic.probes import TerrainProbe
    from partymimic.visual_camera import VisualCamera, camera_state as pack_camera
    box_count = max(1, max(len(explicit_names[name]) for name in motion.names))
    terrain.probe = TerrainProbe(robot, dev, box_count=box_count)
    print(f"TerrainProbe and D435: up to {box_count} boxes per scene", flush=True)
    if args.passive_door:
        from partymimic import door
        if box_count != 2 or any(v and v != door.CLOSED for v in explicit_names.values()):
            raise ValueError("Expected only flat ground and door panel/bar")
        door.load_reference(motion, args.motion_dir)
    terrain.SCAN_DIM = terrain.probe.dim + 2*int(args.passive_door)
    print(f"TerrainProbe: {terrain.SCAN_DIM//4} points, reach={terrain.probe.reach}",flush=True)
if args.acp:
    from partymimic.probes import TerrainProbe
    from partymimic.acp.stage1 import Stage1, Tracker, contact_loss, reference_lanes
    terrain.probe = TerrainProbe(robot, dev, box_count=max(1, int((motion.terrain_boxes[..., 2] > -9).sum(-1).max())))
    terrain.SCAN_DIM = terrain.probe.dim
layout = XiLayout(robot, dev)
normalize_xi = layout.normalize
_rc, _s = RewardCfg(), args.std_scale
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing,
          RewardCfg(body_pos_std=_rc.body_pos_std * _s, body_ori_std=_rc.body_ori_std * _s,
                    root_pos_std=_rc.root_pos_std * _s, root_ori_std=_rc.root_ori_std * _s,
                    w_wrist=args.wrist_kernel, wrist_std=_rc.body_pos_std * _s * args.wrist_std_mult),
          proprio_only=args.velocity or args.acp)
pipe = ObsPipeline(robot, mdp, layout, dev, PHYSICS_DT)
# every update and the collection step run as CUDA graphs: the sensing chain must be stateless
assert not pipe.stateful, f"{args.robot}: stateful sensing (filters, delays) is not supported"
K, Hh, HZ = args.goal_frames, args.hist, args.horizon
GOAL_DIM = motion.goal_dim(K)
CRITIC_IN = inv_dim(J) + mdp.critic_extra + GOAL_DIM + (2 if xy_goal else 0)

widths = lambda s: tuple(int(x) for x in s.split(","))  # noqa: E731
networks.RunningNorm.no_sync = True
rotations.ELEMENTWISE = True

ACT_LAG = widths(args.act_lag)
wm = WorldModel(J, layout.dim, use_prev_action=robot.has_action_delay or ACT_LAG[1] > 0, hidden=widths(args.wm_hidden),
                structured=args.wm_structured, dt=CONTROL_DT, support_sites=18 if stage3 else 9 if args.acp else 0).to(dev)  # fmt: skip
if args.depth:
    from partymimic.d435 import D435
    from partymimic.depth import JointDepthPolicy, warm_start
    from functools import partial
    policy_cls = partial(JointDepthPolicy, depth_resolution=args.depth_resolution, depth_terrain_cmd=args.depth_terrain_cmd, depth_cnn=args.depth_cnn,
                         depth_zero_terrain=args.depth_zero_terrain, depth_goal_xy=args.depth_goal_xy)
    depth_camera = VisualCamera(terrain.probe, dev, args.depth_resolution) if args.depth_cnn else D435(dev, resolution=args.depth_resolution)
    if args.depth_zero_terrain:
        print("Zero terrain: camera disabled, CNN input and WM/critic probes fixed to zero", flush=True)
    print(f"Hip50 D435: {args.depth_resolution}, {len(depth_camera.rays)} rays, lag {'3-4' if args.depth_cnn else 1}", flush=True)
elif args.velocity:
    from partymimic.velocity import JointVelocityPolicy
    policy_cls = JointVelocityPolicy
else:
    policy_cls = Policy
if post_training:
    from partymimic.acp.post import PostTask
    from partymimic.acp.post_reward import auxiliary_loss
    from partymimic.acp import variants
    post = acp = mdp.acp = PostTask(robot, mdp, args, layout)
    pi = post.actor
    if post.mixed:
        CRITIC_IN += 1
    with open(os.path.join(args.log_dir, "contacts.json"), "w") as stream:
        json.dump(acp.labels.report, stream, indent=2)
elif args.acp:
    acp = mdp.acp = Stage1(robot, mdp, HZ, csi_envs=args.num_envs if args.acp_episode_csi else 0,
                           subset=getattr(args, "acp_stage1_subset", None), obstacle_only=args.acp_obstacle_only)
    if args.acp_forward_starts:
        from partymimic.acp.h_study import StartSampler
        acp.start_sampler = StartSampler(motion, args.num_envs, args.motion_dir, "G10",
                                         right_foot_only=args.acp_right_foot_start,
                                         all_flat_starts=args.acp_all_flat_starts)
        acp.flat = acp.start_sampler.original
    if args.acp_hybrid_reward:
        from partymimic.acp.hybrid_reward import HybridReward
        acp.paper = HybridReward(acp, label_weight=args.acp_label_weight)
        if args.acp_forward_starts:
            acp.paper.ids = torch.as_tensor(acp.paper.ids, device=motion.q.device)
        if getattr(args, "acp_flat_no_contact", False):
            acp.labels.disable_flat_plan(acp.m)
            acp.paper.flat_no_contact = True
            print("ACP G10: flat contact plan and contact rewards disabled", flush=True)
        print("ACP G hybrid: 14 bodies, std_scale", args.std_scale, "support", args.acp_label_weight,
              "slip 0.25, max step", acp.paper.step_max, flush=True)
    elif args.acp_paper_reward:
        from partymimic.acp.paper_reward import PaperReward
        acp.paper = PaperReward(acp, robot, layout, label_weight=args.acp_label_weight,
                                surface_only=args.acp_surface_support)
        print("ACP Stage 1 Table 3 rewards, label", args.acp_label_weight, "surface", args.acp_surface_support,
              "episode CSI", args.acp_episode_csi, "dt", CONTROL_DT, flush=True)
    if dagger_mode:
        from partymimic.acp import dagger
        from partymimic.acp.svm_goal import svm_goal
        pi = dagger.DaggerTracker(student_rl=dagger_mode == "rl").to(dev)
        action_replay = dagger.DaggerReplay(args.num_envs, args.acp_dagger_steps, dev)
        dagger_stats = torch.zeros(4, device=dev)
        CRITIC_IN += 1
        print(f"ACP DAgger: reference 1067 MBRL, contact 527 {dagger_mode}, direct ELU {dagger.WIDTHS} -> 27, "
              f"{args.acp_dagger_steps} steps x {args.num_envs//2} student lanes, "
              f"action weight {args.acp_dagger_weight:g}", flush=True)
    elif args.acp_v5:
        from partymimic.acp.v5 import V5Tracker
        from partymimic.acp.svm_goal import svm_goal
        acp.v5 = True
        pi = V5Tracker(command_dim=2 if xy_goal else 3, svm=args.acp_svm_goal,
                       reference_contacts=args.acp_v5_ref_contacts, latent_dim=getattr(args, "acp_latent_dim", 32)).to(dev)
        ref_dim = 630 if args.acp_svm_goal else 717 if args.acp_v5_ref_contacts else 690
        print(f"ACP V5 actor: reference {ref_dim}, contact {962 if xy_goal else 963}, "
              f"decoder {pi.dec[0].in_features}, latent {pi.enc[-1].out_features}", flush=True)
    else:
        pi = Tracker(GOAL_DIM if args.acp_dual_encoder else 0, command_dim=2 if xy_goal else 3).to(dev)
        if not args.acp_dual_encoder:
            print(f"ACP contact-only tracker: {pi.net[0].in_features} -> 512 -> 256 -> 128 -> 27, "
                  f"ELU, {Hh} frames, {args.num_envs} contact environments", flush=True)
    if args.acp_dual_encoder:
        print(f"ACP dual encoder: {args.num_envs // 2} reference + {args.num_envs // 2} contact, "
              f"{K} reference frames, latent weight {args.acp_latent_weight:g}", flush=True)
    with open(os.path.join(args.log_dir, "contacts.json"), "w") as stream:
        json.dump(acp.labels.report, stream, indent=2)
else:
    pi = policy_cls(mdp.obs_dim, GOAL_DIM, J, hist=Hh, enc_hidden=widths(args.enc_hidden), dec_hidden=widths(args.dec_hidden),
                **policy_kwargs(vars(args), robot)).to(dev)
Q0 = torch.tensor(robot.default_joint_pos_list(), device=dev)


def fit_kp2q(dst: networks.FrozenMLP) -> None:
    """--kp_skip: fit kp2q (goal -> q_ref(f+1) - q0) on all library frames but a held-out 5%, then copy it into dst."""
    g = torch.Generator(device=dev).manual_seed(args.seed)
    perm = torch.randperm(motion.num_frames, device=dev, generator=g)
    val, tr = perm[: motion.num_frames // 20], perm[motion.num_frames // 20 :]
    data = lambda f: (motion.goal(f, K), motion.future_joints(f, 1)[:, 0] - Q0)  # noqa: E731
    X0 = motion.goal(tr[torch.randint(len(tr), (65536,), device=dev, generator=g)], K)
    mu, sd = X0.mean(0), X0.std(0).clamp(min=1e-3)
    net = networks.mlp(GOAL_DIM, list(widths(args.kp_hidden)), J).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    t0 = time.time()
    for step in range(args.kp_steps):
        for grp in opt.param_groups:
            grp["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * step / args.kp_steps))
        X, Y = data(tr[torch.randint(len(tr), (8192,), device=dev, generator=g)])
        loss = ((net((X - mu) / sd) - Y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        se, se0 = torch.zeros(J, device=dev), torch.zeros(J, device=dev)
        for s in range(0, len(val), 65536):
            X, Y = data(val[s : s + 65536])
            se += ((net((X - mu) / sd) - Y) ** 2).sum(0)
            se0 += (Y**2).sum(0)
    rms, rms0 = (se / len(val)).sqrt(), (se0 / len(val)).sqrt()
    print(f"--kp_skip: kp2q fit in {time.time() - t0:.0f} s, held-out joint RMS {rms.mean():.4f} rad (max {rms.max():.4f}; "
          f"default pose {rms0.mean():.4f})", flush=True)
    dst.load_from(net, mu, sd)


if args.kp_skip:
    fit_kp2q(pi.kp2q)
if args.depth:
    warm_start(pi, wm, args.depth_flat_init, args.depth_wm_init)
flat_teacher = None
if args.depth_flat_teacher:
    from partymimic.depth import flat_distillation, load_flat_teacher
    flat_teacher = load_flat_teacher(args.depth_flat_teacher, ldev, Hh)
    print(f"Flat actor distillation: {args.depth_flat_teacher}, weight={args.depth_distill_weight}", flush=True)
pi_l = copy.deepcopy(pi).to(ldev) if args.pipeline else pi  # --pipeline: the trained policy; pi acts with its copy
critic = Critic(CRITIC_IN).to(ldev)
future_motion = None
policy_modules = pi_l
if args.acp_future_weight:
    from partymimic.acp.future_motion import FutureMotion
    future_motion = FutureMotion(Q0).to(ldev)
    policy_modules = nn.ModuleList([pi_l, future_motion])
    future_stats = torch.zeros(3, device=ldev)
    print(f"ACP future motion: 100/200 ms, 2 x 69 targets, weight {args.acp_future_weight:g}", flush=True)
assert not args.lr_decay_by or args.lr_decay_ret > 0, "--lr_decay_by needs --lr_decay_ret"
# the learning rate is a device tensor (filled every iteration) and Adam keeps its step on the GPU, so the captured
# optimizer steps follow the schedule
adam_kw = lambda d: {"fused": True, "capturable": True, "lr": torch.tensor(args.lr, device=d)}  # noqa: E731
from partymimic.optim import FlatAdam, MuonAdam

if args.wm_opt == "muon":
    opt_wm = MuonAdam(wm, [wm.net], lr=args.lr, betas=(0.9, 0.999), fused=True, capturable=True, flat_adam=True,
                      weight_decay=args.muon_wd)
else:
    opt_wm = torch.optim.Adam(wm.parameters(), **adam_kw(dev))
if planner_only:
    # The checkpoint format retains an empty optimizer slot. Never step the frozen tracker.
    opt_pi = torch.optim.Adam(pi_l.parameters(), **adam_kw(ldev))
elif args.pi_opt == "muon":
    if post_training:
        mlps = variants.policy_mlps(pi_l)
    elif dagger_mode:
        mlps = [pi_l.teacher.net, pi_l.student.net]
    elif args.acp_v5:
        mlps = [pi_l.enc, pi_l.dec, pi_l.contact_encoder]
    elif args.acp_dual_encoder:
        mlps = [pi_l.reference_encoder, pi_l.contact_encoder, pi_l.decoder]
    else:
        mlps = [pi_l.net] if args.acp else [pi_l.enc, pi_l.dec]
    if args.velocity:
        mlps.extend([pi_l.velocity_enc.command, pi_l.velocity_enc.head])
    if args.depth:
        mlps.append(pi_l.vision.net)
    opt_pi = MuonAdam(policy_modules, mlps, lr=args.lr, betas=(args.pi_beta1, 0.95), fused=True, capturable=True,
                      io=args.pi_muon_io, weight_decay=args.muon_wd)
else:
    opt_pi = torch.optim.Adam(policy_modules.parameters(), betas=(args.pi_beta1, 0.95), **adam_kw(ldev))
NONFINITE = torch.zeros((), dtype=torch.long, device=ldev)  # skipped non-finite policy updates
pi_avg = torch.optim.swa_utils.AveragedModel(pi_l, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.pi_ema),
                                             use_buffers=True) if args.pi_ema > 0 else None  # fmt: skip
opt_v = FlatAdam(critic.parameters(), args.lr)

GC_ON = args.v_gcons > 0
SIL_DIAG = torch.zeros(2, device=ldev)  # --sil: share of starts with G > V, self-imitation loss
GC_DIAG = torch.zeros(3, device=ldev)  # --v_gcons: relative squared error of grad_s V, cosine, mean squared target
GC_DEN_REF = torch.zeros((), device=ldev)  # --gc_den_floor: average of the mean squared target before --gc_den_ref_it
GC_REF_ON = torch.ones((), device=ldev)  # 1 while that average is taken
KP_DIAG = torch.zeros(1, device=ldev)  # --kp_aux: RMS error (rad) of the latent's joint-position prediction
VELOCITY_DIAG = torch.zeros((), device=ldev)
ACP_DUAL_DIAG = torch.zeros(4, device=ldev)  # latent MSE, reference share, reference/contact imagined reward
# long-training guards (inside the graphs): running means of the world-model / critic losses (--wm_guard / --v_guard),
# skipped steps since the last log line, and the share of the critic's unclipped outputs beyond --v_clip (EMA)
WM_EMA, WM_SKIP = torch.zeros((), device=dev), torch.zeros((), device=dev)
V_EMA, V_SKIP = torch.zeros((), device=ldev), torch.zeros((), device=ldev)
V_SAT = torch.zeros((), device=ldev)
ALPHA = torch.tensor(robot.action_scale_list(), device=ldev)  # action units -> joint-setpoint radians

start_it, wall_offset, sim_steps = 0, 0.0, 0


def load_opt_states(ck: dict):
    """Optimizer states of a checkpoint; the device learning-rate tensors are kept (filled)."""
    lr_t = {id(o): [g["lr"] for g in o.param_groups] for o in (opt_wm, opt_pi, opt_v)}
    opt_wm.load_state_dict(ck["opt_wm"]), opt_pi.load_state_dict(ck["opt_pi"]), opt_v.load_state_dict(ck["opt_v"])
    for o in (opt_wm, opt_pi, opt_v):
        for g, lr0 in zip(o.param_groups, lr_t[id(o)]):
            if torch.is_tensor(lr0) and g["lr"] is not lr0:
                lr0.fill_(float(g["lr"]))
                g["lr"] = lr0


INIT_BINS = None  # --resume: reset-sampler statistics, copied into the simulator once it exists
RESUME_CTRL = None  # --resume: the control state of last.pt, applied once the objects exist
if args.resume:
    # needs the full training state: last.pt. "pi" is the Polyak average with --pi_ema (what evaluation uses), so the
    # live policy comes from "pi_live" and the average from "pi_avg"
    ck = torch.load(args.resume, map_location=dev, weights_only=False)
    assert "opt_pi" in ck, f"--resume {args.resume}: no optimizer state (use last.pt)"
    if args.acp_future_weight != ck["args"].get("acp_future_weight", 0.):
        raise ValueError("Resume with the original ACP future motion weight")
    for key in ("acp_dagger", "acp_dagger_weight", "acp_dagger_steps", "acp_stage1_subset", "acp_flat_no_contact"):
        if vars(args).get(key) != ck["args"].get(key):
            raise ValueError(f"Resume with the original {key}")
    if future_motion is not None:
        future_motion.load_state_dict(ck["acp_future"])
    check_pruned(ck.get("args", {}), what=args.resume)
    if xy_goal and ck["args"].get("acp_terrain_goal", "lookahead") != terrain_goal:
        raise ValueError("Checkpoint ACP terrain goal mismatch")
    if ck["args"].get("acp_command", "velocity") != getattr(args, "acp_command", "velocity"):
        raise ValueError("Checkpoint ACP command mode mismatch")
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck.get("pi_live", ck["pi"])), critic.load_state_dict(ck["critic"])
    pi_l.load_state_dict(ck.get("pi_live", ck["pi"]))
    load_opt_states(ck)
    start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
    if pi_avg is not None:
        if ck.get("pi_avg") is not None:
            pi_avg.load_state_dict(ck["pi_avg"])
        else:  # checkpoint of the code before this fix: "pi" holds the average; continue the EMA from it
            pi_avg.module.load_state_dict(ck["pi"])
            pi_avg.n_averaged.fill_(1)
            print(f"--resume: no pi_avg in {args.resume}; EMA continued from the saved averaged policy 'pi'", flush=True)
    RESUME_CTRL = ck.get("ctrl")
    if RESUME_CTRL is not None:
        INIT_BINS = {k: v.to(dev) for k, v in RESUME_CTRL["env_bins"].items()}
    else:
        print(f"--resume: no control state in {args.resume}; LR trigger and reset statistics restart", flush=True)
    # a warm restart either way: the replay buffer, simulator state and random streams are not saved
    del ck
elif post_training:
    ck = torch.load(args.init, map_location="cpu", weights_only=True)
    post.initialize(ck, wm, critic)
    if planner_only:
        wm.requires_grad_(False)
        critic.requires_grad_(False)
    del ck
elif args.init:
    ck = torch.load(args.init, map_location=dev, weights_only=False)
    assert "critic" in ck, f"--init {args.init}: no critic (use last.pt)"
    check_pruned(ck.get("args", {}), what=args.init)
    if xy_goal and ck["args"].get("acp_terrain_goal", "lookahead") != terrain_goal:
        raise ValueError("Checkpoint ACP terrain goal mismatch")
    if ck["args"].get("acp_command", "velocity") != getattr(args, "acp_command", "velocity"):
        raise ValueError("Checkpoint ACP command mode mismatch")
    try:
        wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck.get("pi_live", ck["pi"])), critic.load_state_dict(ck["critic"])
    except RuntimeError as e:
        skip = {"log_dir", "motion_dir", "motion_prior", "init", "resume", "iterations", "seed", "ckpt_every", "ckpt_at"}
        diff = {k: v for k, v in ck.get("args", {}).items() if k not in skip and k in vars(args) and getattr(args, k) != v}
        raise SystemExit(f"--init {args.init}: the networks differ from this run's ({str(e).splitlines()[0]}); "
                         f"options of the checkpoint that differ from this run: {diff}") from e
    pi_l.load_state_dict(ck.get("pi_live", ck["pi"]))
    if pi_avg is not None:
        pi_avg.module.load_state_dict(ck["pi"])
        pi_avg.n_averaged.fill_(1)
    print(f"--init: weights of {args.init} (it {ck['iteration']})", flush=True)
    del ck


# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(dev)  # fmt: skip


def _wm_rollout(s, a, a_prev, xi):
    S = unflatten_state(s[:, 0])
    preds, speeds = [], []
    for j in range(args.wm_window):
        step = wm_transition(S, a[:, j], a_prev[:, j], normalize_xi(xi[:, j]))
        if args.acp:
            S, pred = step
            speeds.append(pred)
        elif args.passive_door:
            S, (_, speed) = step
            speeds.append(speed)
        else:
            S = step
        preds.append(S)
    states = tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))
    return (states, torch.stack(speeds, 1)) if args.passive_door or args.acp else states


_FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FEET = [robot.tracked_bodies.index(b) for b in _FEET] if all(b in robot.tracked_bodies for b in _FEET) else []
mdp.feet = FEET
assert args.contact_reward == 0 or FEET, "--contact_reward needs foot bodies (g1)"
if not args.acp or (args.acp_v5 and not args.acp_hybrid_reward and not post_training):
    motion.set_ref_contact(FEET)


def _wm_err(S_hat, s1, mask):
    std = torch.maximum(wm.inc_norm.std(), ERR_FLOOR)
    S1 = unflatten_state(s1)
    e = (wm.state_error(S_hat, S1) / std) ** 2  # (B, k, D)
    e = e.mean(-1)
    return (e * mask).sum() / s1.shape[0], e[:, -1]


def _imag_step(S, o_hist, a_prev, f, xi, xi_n, g, z, depth=None, use_reference=None):
    acp_alignment = None
    if dagger_mode:
        a = pi.mixed(*acp.actor_inputs(o_hist, S, f), svm_goal(motion, f, S), use_reference)
    elif args.acp_dual_encoder:
        ref_input = z if args.acp_v5 and not args.acp_v5_ref_contacts else g
        if args.acp_svm_goal:
            ref_input = pi.encode(svm_goal(motion, f, S))
        a, acp_alignment = pi.mixed(*acp.actor_inputs(o_hist, S, f), ref_input, use_reference,
                                   align=args.acp_latent_weight > 0)
    elif args.acp:
        a = acp.act(pi, o_hist, S, f)
    elif args.depth:
        a, align = pi.visual(o_hist, z, depth_control(S, f), depth, align=args.velocity_align > 0)
    elif args.velocity:
        a, align = pi.mixed(o_hist, z, motion.velocity_command[f], align=args.velocity_align > 0)
    else:
        a, align = pi(o_hist, g, z), None
    if args.acp:
        S1, align = wm.step_c(S, a, a_prev, xi_n)
        if args.acp_v5 and not args.acp_hybrid_reward:
            align = None  # Under the V5 reward, support labels supervise only the WM.
    elif args.passive_door:
        S1, hinge = wm.step_c(S, a, a_prev, xi_n)
        xi_n = door.context(xi_n, *hinge)
    else:
        S1 = wm.step(S, a, a_prev, xi_n)
    f1 = f + 1
    o1 = mdp.add_noise(mdp.obs(S1, a, xi, f1))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    return S1, a, o_hist, f1, align, xi_n, acp_alignment


def _imag_goals(f):
    """Goals of the reference frames f .. f + H (they do not depend on the imagined states) and the policy's motion
    latents of the first H, each as one batched pass (None with --ref_enc xattn, whose latent depends on the state)."""
    fs = (f.unsqueeze(0) + torch.arange(HZ + 1, device=f.device).unsqueeze(1)).flatten()
    G = motion.goal(fs, K).view(HZ + 1, f.shape[0], -1)
    if args.acp_svm_goal or (args.acp and not args.acp_v5) or args.acp_v5_ref_contacts or args.ref_enc != "mlp":
        return G, [None] * HZ
    return G, pi.encode(G[:HZ].flatten(0, 1)).view(HZ, f.shape[0], -1)


STEP_MAX = getattr(acp.paper, "step_max", 15 * CONTROL_DT) if args.acp_paper_reward else .1


def _reward_term(S, f, a, a_prev, support=None, prev2=None, initial=None, xi=None):
    if args.acp_paper_reward:
        reward = acp.paper.reward(S, f, a, a_prev, prev2, initial, xi, prediction=support)
    elif args.acp and not args.acp_v5:
        reward = acp.reward(S, f, a, a_prev, prediction=support)
    else:
        reward = mdp.reward(S, f, a, a_prev, w_contact=args.contact_reward)
    if args.depth_cnn or args.acp_v5 or xy_goal:
        # Match the visual recipe's single smooth threshold on the worse normalized error.
        height = (motion.root_p[f, 2] - S[0][..., 2]).abs() / mdp.cfg.term_height
        tilt = (motion.root_R[f, 2, 2] - S[1][..., 2, 2]).abs() / mdp.cfg.term_tilt
        return reward, torch.sigmoid((torch.maximum(height, tilt) - 1) / .05)
    return reward, mdp.soft_termination(S, f)


def _gae_targets(V, rews, dones):
    """GAE(lambda) returns over the imagined transitions; V is (H+1, B), bootstrapped from V[-1]."""
    R = V[-1]
    targets = []
    for t in range(HZ - 1, -1, -1):
        R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R)
        targets.append(R)
    return torch.stack(targets[::-1])


def V(X):
    """The critic's value, clipped with --v_clip."""
    return _clip_v(critic(X))


def _clip_v(v):
    return v.clamp(-args.v_clip, args.v_clip) if args.v_clip > 0 else v


def _critic_loss(X, Y):
    if args.v_clip_raw:
        return ((critic(X) - Y) ** 2).mean()
    return ((V(X) - Y) ** 2).mean()


@torch.no_grad()
def real_returns(s, xi_n):
    """--sil: the discounted return the simulator recorded over the HZ transitions from each start (the
    training reward recomputed on the recorded states: the simulator stores it without the contact term), bootstrapped
    with the critic if the episode did not end; (B,) returns, (B,) 1 where the whole window is recorded, (B, J) the
    recorded action at the start."""
    w, ok = buffer.forward_from(s["age"], s["env"], HZ, ("s1", "a", "a_prev", "f", "done", "cut"))
    ok = ok & ~(w["cut"] & ~w["done"]).any(0)
    B = ok.shape[0]
    S1 = unflatten_state(w["s1"].flatten(0, 1))
    r, _ = reward_term(S1, (w["f"] + 1).flatten(), w["a"].flatten(0, 1), w["a_prev"].flatten(0, 1))
    alive = torch.cumprod(1 - w["done"].float(), 0)
    c_t = torch.cat((torch.ones(1, B, device=dev), alive[:-1]), 0)
    disc = args.gamma ** torch.arange(HZ, device=dev, dtype=torch.float32).unsqueeze(-1)
    f_end = w["f"][-1] + 1
    X_end = critic_input_c(unflatten_state(w["s1"][-1]), f_end, xi_n, motion.goal(f_end, K))
    G = (disc * c_t * r.view(HZ, B)).sum(0) + args.gamma**HZ * alive[-1] * V(X_end)
    return G, ok.float(), w["a"][0]


def _wm_norm_data(S0, S1, a, a_prev, xi):
    return wm.inputs(S0, a, a_prev, normalize_xi(xi)), wm.targets(S0, S1), WorldModel.increments(S0, S1)


def _critic_input(S, f, xi_n, g):
    if xy_goal:
        cmd = reference_command(motion, S, f)
        # The H5 critic adds its branch bit after BOTH command components. This
        # preserves the Stage 1 columns and the contact-only export projection.
        g = torch.cat((g[:, :-1], cmd, g[:, -1:]), -1) if h_study == "H5" else torch.cat((g, cmd), -1)
    return torch.cat((mdp.critic_features(S, f, xi_n), g), -1)


# Avoid unrolling the full differentiable probe tree eight times in one graph.
wm_transition = torch.compile(wm.step_c if args.passive_door or args.acp else wm.step) if args.depth_cnn or args.acp else wm.step
wm_rollout = _wm_rollout if args.depth_cnn or args.acp else torch.compile(_wm_rollout)
wm_err = torch.compile(_wm_err)
imag_step = torch.compile(_imag_step)
reward_term = torch.compile(_reward_term)
critic_input_c = torch.compile(_critic_input)
wm_norm_data_c = torch.compile(_wm_norm_data)
gae_targets_c = torch.compile(_gae_targets)
critic_loss_c = torch.compile(_critic_loss)


def lr_at(it: int) -> float:
    if args.lr_decay_iters == -1:
        return args.lr
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


# ------------------------------------------------------------------------------------------------
mirror = Mirror(robot, layout.slices, dev) if args.wm_mirror > 0 else None


def _mirror_windows(w: dict, n: int) -> dict:
    """Replace the first n windows by their mirror images (states, actions, sim context)."""
    out = dict(w)
    ms = lambda x: flatten_state(mirror.state(unflatten_state(x)))  # noqa: E731
    for k, fn in (("s", ms), ("s1", ms), ("a", mirror.joints), ("a_prev", mirror.joints), ("xi", mirror.xi)):
        out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
    return out


def wm_update():
    w = buffer.sample_windows(args.wm_batch, args.wm_window)
    if mirror is not None:
        w = _mirror_windows(w, int(args.wm_batch * args.wm_mirror))
    S_hat = wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
    if args.acp:
        S_hat, support = S_hat
    if args.passive_door:
        S_hat, speeds = S_hat
    loss, e_last = wm_err(S_hat, w["s1"], w["mask"])
    if args.acp:
        aux = (auxiliary_loss if post_training else contact_loss)(support, w["support"], w["mask"])
        acp.wm_loss.copy_(aux.detach() / args.wm_window)
        loss = loss + .1 * aux
    if args.passive_door:
        # The next replay row holds the *measured* speed only inside an uncut window.
        error = (speeds[:, :-1] - w["xi"][:, 1:, -7]) / .2
        loss = loss + .1 * (error.square()*w["mask"][:, 1:]).sum()/args.wm_batch
    if planner_only:
        mask = w["mask"][:,-1]
        return loss.detach() / args.wm_window, (e_last.detach() * mask).sum() / mask.sum().clamp_min(1)
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    if args.wm_guard > 0:  # skip an update whose loss is far above its running mean (or not finite)
        l = loss.detach()
        ok = torch.isfinite(l) & torch.isfinite(gn) & ((WM_EMA <= 0) | (l < args.wm_guard * WM_EMA))
        WM_SKIP.add_((~ok).float())
        WM_EMA.copy_(torch.where(ok, torch.where(WM_EMA > 0, 0.99 * WM_EMA + 0.01 * l, l), WM_EMA))
        for p in wm.parameters():
            if p.grad is not None:
                p.grad.copy_(torch.where(ok, p.grad, 0.0))
        opt_wm.step(ok=ok)
    else:
        opt_wm.step()
    m = w["mask"][:, -1]
    return loss.detach() / args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)


HOOK = os.environ.get("PM_HOOK")  # diagnostics: a script exec'd in these globals before the listed iterations
HOOK_AT = {int(x) for x in os.environ.get("PM_HOOK_AT", "").split(",") if x}
PI_FLAT_SHARE = torch.zeros((), device=ldev)


def sample_valid_starts(B: int):
    # fixed-size selection without reading the valid count on the host: stable-sort the valid candidates first (only
    # starts within H frames of a clip end are invalid, < 1% of a large library); fewer than B valid ones (a library of
    # a few short clips) are repeated cyclically
    lp = args.start_alloc == "lp"
    s, h = buffer.sample_starts((4 if lp else 2) * B, Hh)
    f = s["f"]
    ok = f + HZ <= motion.clip_end[motion.clip_id[f]]
    if lp:  # B starts without replacement, probability ~ target share / data share of their group (Gumbel top-k)
        gum = -torch.log(-torch.log(torch.rand(f.shape, device=f.device).clamp(1e-20, 1 - 1e-7)))
        key = torch.where(ok, ALLOC.start_weight(f).log() + gum, torch.full_like(gum, -1e9))
        idx = torch.topk(key, B).indices
        idx = torch.where(ok[idx], idx, idx[0])
        return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}
    prio = (~ok).to(torch.uint8)
    order = torch.sort(prio, stable=True).indices
    j = torch.arange(B, device=f.device)
    nv = ok.sum().clamp(min=1)
    idx = order[torch.where(j < nv, j, j % nv)]
    if terrain_stats:
        PI_FLAT_SHARE.copy_((~motion.clip_has_terrain[motion.clip_id[f[idx]]]).float().mean())
    return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}


@torch.no_grad()
def ema_update():
    """The EMA step of ``AveragedModel.update_parameters`` (same lerp) without its host-side first-call test; the
    host-side counter n_averaged is advanced by the training loop."""
    avg = list(pi_avg.module.parameters()) + list(pi_avg.module.buffers())
    live = [t.detach() for t in list(pi.parameters()) + list(pi.buffers())]
    assert all(t.is_floating_point() for t in avg)
    torch._foreach_lerp_(avg, live, 1 - args.pi_ema)


class Graphed:
    """Run ``fn`` eagerly until ``ready()``; then eagerly on a side stream for ``warmup`` calls, capture it as a CUDA
    graph on the next call and replay it from then on. Each call is one update; outputs are cloned out of the graph pool."""

    def __init__(self, fn, ready, warmup: int = 3):
        self.fn, self.ready, self.warmup, self.calls, self.graph, self.out = fn, ready, warmup, 0, None, None

    def __call__(self):
        if self.graph is None and not self.ready():
            return self.fn()
        self.calls += 1
        if self.calls <= self.warmup:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                out = self.fn()
            torch.cuda.current_stream().wait_stream(side)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # return the eager phase's cached blocks before the graph takes its own pool
            t0 = time.time()
            self.graph = torch.cuda.CUDAGraph()
            # a capture stream of the current device (torch.cuda.graph's default one is made once, on the first device)
            with torch.cuda.graph(self.graph, stream=torch.cuda.Stream()):
                self.out = self.fn()
            torch.cuda.synchronize()
            print(f"cuda_graph: captured {self.fn.__name__} in {time.time() - t0:.1f} s, "
                  f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved", flush=True)  # fmt: skip
        self.graph.replay()
        return tuple(x.clone() for x in self.out)


def gated_step(opt, gn):
    """Skip a non-finite update without a host read: zero the gradients on the GPU and gate the optimizer step
    (parameters and all optimizer state unchanged); counted in the log column nonfinite."""
    finite = torch.isfinite(gn)
    NONFINITE.add_((~finite).long())
    if h_study == "H7" and opt is opt_pi:
        # The fused and Muon optimizers gate both parameters and optimizer states.
        finite = finite & post.unlock
    for p in policy_modules.parameters():
        if p.grad is not None:
            p.grad.copy_(torch.where(finite, p.grad, 0.0))
    if isinstance(opt, torch.optim.Optimizer):
        opt.found_inf = (~finite).float()  # the fused kernel skips the step and undoes the step count
        try:
            opt.step()
        finally:
            opt.found_inf = None
    else:
        opt.step(ok=finite)


def _rot_vee(M):
    """(..., 3, 3) -> (..., 3): the axial vector of M - M^T."""
    return torch.stack((M[..., 2, 1] - M[..., 1, 2], M[..., 0, 2] - M[..., 2, 0], M[..., 1, 0] - M[..., 0, 1]), -1)


def _gc_coords(g, R, scale):
    """--v_gcons: a state-shaped tuple as one vector times the per-coordinate scales; the rotation part as its pairing with
    body-frame rotations (tangent to SO(3))."""
    parts = (g[0], _rot_vee(R.transpose(-1, -2) @ g[1]), *g[2:])
    return torch.cat([p.flatten(1) for p in parts], -1) * scale


def _gc_scale(S_c, B):
    """--v_gcons: per-coordinate std of the one-step changes along the imagined windows (rotations as rotation vectors)."""
    xs = [x.view(HZ + 1, B, *x.shape[1:]) for x in S_c]
    d = (xs[0][1:] - xs[0][:-1], 0.5 * _rot_vee(xs[1][:-1].transpose(-1, -2) @ xs[1][1:]), *(x[1:] - x[:-1] for x in xs[2:]))
    return torch.cat([v.flatten(2) for v in d], -1).flatten(0, 1).std(0).clamp(min=1e-6)


def value_grad_targets(Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat):
    """--v_gcons: grad_{S_k} G_k for k = 1..H-1, G_k the imagined return from S_k bootstrapped with V(S_H): the BPTT state
    gradients of the policy loss (retained on Ss) minus the direct terms of the reward and soft termination at S_k (they
    belong to the step into S_k), over gamma^k c_k. Returns the state-shaped targets ((H-1) B rows) and a mask c_k > 0.5."""
    H, B = r.shape
    n = (H - 1) * B
    with torch.no_grad():
        G, Gs = v_boot.detach().float(), []
        for t in range(H - 1, 0, -1):
            G = r[t].detach() + args.gamma * (1 - d[t].detach()) * G
            Gs.append(G)
        Gk = torch.stack(Gs[::-1])  # G_1 .. G_{H-1}
        ct = c_t.detach()
        disc = args.gamma ** torch.arange(H, device=dev, dtype=torch.float32).unsqueeze(-1)
        w_r = (disc * ct)[:-1].flatten()  # reward at S_{t+1}: gamma^t c_t
        w_d = (args.gamma * disc * ct)[:-1].flatten() * Gk.flatten()  # termination at S_{t+1}: gamma^{t+1} c_t G_{t+1}
        ck = (disc * ct)[1:]  # gamma^k c_k
    S_leaf = tuple(x[:n].detach().requires_grad_() for x in S_all)
    rl, dl = reward_term(S_leaf, f_all[:n], A_flat[:n].detach(), Ap_flat[:n].detach())
    loc = torch.autograd.grad((w_r * rl - w_d * dl).sum(), S_leaf, allow_unused=True)
    out = []
    for i in range(6):
        cs = torch.stack([Ss[k][i].grad if Ss[k][i].grad is not None else torch.zeros_like(Ss[k][i]) for k in range(H - 1)])
        cs = -B * cs.flatten(0, 1) - (loc[i] if loc[i] is not None else 0)
        out.append(cs / ck.flatten().clamp(min=1e-3).view(-1, *[1] * (cs.dim() - 1)))
    return tuple(out), (ct[1:] > 0.5).float().flatten()


def gcons_loss(S, f, xi_n, g, T, m, scale):
    """--v_gcons on a minibatch of states: a surrogate whose parameter gradient is that of the relative squared error of
    grad_s V (double backward through the critic MLP only: the critic-input Jacobian enters by central differences along
    the error's direction), the error and the masked mean cosine to the target."""
    S = tuple(x.detach().requires_grad_() for x in S)
    X = critic_input_c(S, f, xi_n, g)
    Xl = X.detach().requires_grad_()
    u = torch.autograd.grad(critic(Xl).sum(), Xl, create_graph=True)[0]
    gS = torch.autograd.grad(X, S, grad_outputs=u.detach(), allow_unused=True)
    gS = tuple((x if x is not None else torch.zeros_like(s)).detach().requires_grad_() for x, s in zip(gS, S))
    R = S[1].detach()
    zt = _gc_coords(T, R, scale)
    diff = _gc_coords(gS, R, scale) - zt
    msum = m.sum().clamp(min=1)
    den_raw = (m * (zt**2).sum(-1)).sum() / msum
    den = den_raw
    if args.gc_den_floor > 0:
        d = den_raw.detach()
        GC_DEN_REF.copy_(torch.where(GC_REF_ON > 0, torch.where(GC_DEN_REF > 0, 0.99 * GC_DEN_REF + 0.01 * d, d), GC_DEN_REF))
        den = torch.where(GC_REF_ON > 0, den_raw, torch.maximum(den_raw, args.gc_den_floor * GC_DEN_REF))
    err = (m * (diff**2).sum(-1)).sum() / msum / den.clamp(min=1e-12)
    e = torch.autograd.grad(err, gS)
    with torch.no_grad():
        eps = 0.05 / _gc_coords(e, R, 1 / scale).norm(dim=-1).clamp(min=1e-12)
        shift = lambda sg: tuple(x + sg * eps.view(-1, *[1] * (x.dim() - 1)) * ex for x, ex in zip(S, e))  # noqa: E731
        Je = (critic_input_c(shift(1), f, xi_n, g) - critic_input_c(shift(-1), f, xi_n, g)) / (2 * eps.unsqueeze(-1))
        zg = diff + zt
        cos = (m * (zg * zt).sum(-1) / (zg.norm(dim=-1) * zt.norm(dim=-1)).clamp(min=1e-12)).sum() / m.sum().clamp(min=1)
    return (u * Je).sum(), err.detach(), cos, den_raw.detach()


CS = {}  # the policy step's imagined windows for the critic fit


def policy_chunk():
    B = args.pi_batch // args.pi_chunks
    if post_training:
        if post.mixed:
            s, h = variants.mixed_starts(buffer, motion, B, HZ, Hh)
            if terrain_stats:
                PI_FLAT_SHARE.copy_((~motion.clip_has_terrain[motion.clip_id[s["f"]]]).float().mean())
        else:
            s, h = post.starts(B) if stage3 else sample_valid_starts(B)
        if stage3 and terrain_stats:
            flat_ref = ~motion.clip_has_terrain[motion.clip_id[s["f"][:B//2]]]
            flat_goal = s["route"][B//2:, 5] == 0
            PI_FLAT_SHARE.copy_(torch.cat((flat_ref, flat_goal)).float().mean())
        set_requires_grad(wm, False)
        set_requires_grad(critic, False)
        return post.rollout(s, h, wm_transition, critic_input_c, V, CS)
    s, h = sample_valid_starts(B)
    S = unflatten_state(s["s"])
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    xi_n = normalize_xi(xi)
    with torch.no_grad():
        o_hist = mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
    o_hist = mdp.add_noise(o_hist)
    o_hist0 = o_hist
    set_requires_grad(wm, False)
    set_requires_grad(critic, False)
    G_all, Z_all = _imag_goals(f)
    g0, g = G_all[0], G_all[HZ]
    S0 = S
    Ss, As, Aps, Fs, alignments = [], [], [], [], []
    acp_alignments = []
    use_reference = reference_lanes(s["env"]) if args.acp_dual_encoder or dagger_mode else None
    scenes = [xi_n]
    if args.depth_zero_terrain:
        zero_image = torch.zeros(B//2, *depth_camera.shape, device=dev)
    elif args.depth_cnn:
        past = unflatten_state(h["s"][B//2:, -5:])
        feed = pack_camera(past[0],past[1],past[4])
        if args.passive_door:
            feed = torch.cat((feed,h["xi"][B//2:, -5:, -terrain.XI_DIM:-terrain.XI_DIM+14]), -1)
        jitter = torch.rand(B//2,7,device=dev)*2-1
        calibration = depth_camera.calibration(jitter)
    elif args.depth:
        # One control tick of latency. Replay history is padded at episode boundaries.
        camera_state = unflatten_state(h["s"][B//2:, -2])
    for t in range(HZ):
        Aps.append(a_prev)
        if args.depth:
            if args.depth_zero_terrain:
                image = zero_image
            elif args.depth_cnn:
                if t:
                    frame = pack_camera(S[0][B//2:],S[1][B//2:],S[4][B//2:])
                    if args.passive_door:
                        frame = torch.cat((frame,xi_n[B//2:, -terrain.XI_DIM:-terrain.XI_DIM+14].detach()), -1)
                    feed = torch.cat((feed[:,1:],frame[:,None]),1)
                image = depth_camera.read_calibrated(feed, xi[B//2:], calibration)
            else:
                image = depth_camera.observe(camera_state, xi[B//2:])
                camera_state = (S[0][B//2:].detach(), S[1][B//2:].detach())
            S, a_prev, o_hist, f, align, xi_n, _ = imag_step(S, o_hist, a_prev, f, xi, xi_n, G_all[t], Z_all[t], image)
        else:
            S, a_prev, o_hist, f, align, xi_n, acp_alignment = imag_step(
                S, o_hist, a_prev, f, xi, xi_n, G_all[t], Z_all[t], use_reference=use_reference)
            if acp_alignment is not None:
                acp_alignments.append(acp_alignment)
        if args.passive_door:
            scenes.append(xi_n.detach())
        if align is not None:
            alignments.append(align)
        Ss.append(S), As.append(a_prev), Fs.append(f)
    flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
    S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
    f_all = flat(Fs)
    A_flat, Ap_flat = flat(As), flat(Aps)
    if args.acp_paper_reward:
        prev2 = torch.cat((h["a_prev"][:, -2], Ap_flat[:-B]))
        r, d = reward_term(S_all, f_all, A_flat, Ap_flat, flat(alignments), prev2, S0, xi.repeat(HZ, 1))
    elif args.acp and not args.acp_v5:
        r, d = reward_term(S_all, f_all, A_flat, Ap_flat, flat(alignments))
    else:
        r, d = reward_term(S_all, f_all, A_flat, Ap_flat)
    r, d = r.view(HZ, B), d.view(HZ, B)
    boot_input = critic_input_c(S, f, xi_n, g)
    if dagger_mode:
        CS["reference"] = use_reference
        boot_input = dagger.with_branch(boot_input, use_reference)
    v_boot = V(boot_input)
    # survival products as a loop (cumprod's backward reads the host)
    J, c_t, c = actor_objective(r, d, v_boot, args.gamma, loop_cumprod=True)
    r_sum = (c_t * r).detach().sum(0)
    rews, dones = r.detach(), d.detach()
    if dagger_mode:
        loss = dagger.branch_loss(J, use_reference, pi.student_rl)
        imitation, action_mse = pi.imitate(action_replay.sample(B))
        loss = loss + .5 * HZ * args.acp_dagger_weight * imitation
        dagger_stats[:2].add_(torch.stack((imitation.detach(), action_mse)) / args.pi_chunks)
        ACP_DUAL_DIAG.copy_(dagger.branch_metrics(r_sum / (HZ * STEP_MAX), use_reference))
    else:
        loss = -J.mean()
    if flat_teacher is not None:
        # Rows are shuffled replay starts, not contiguous terrain pools. Match the
        # visual half only, scaled per rollout like the per-tick alignment loss.
        vf = s["f"][B//2:]
        flat_start = ~motion.clip_has_terrain[motion.clip_id[vf]]
        distill = flat_distillation(flat_teacher, o_hist0[B//2:], motion.velocity_command[vf], flat_start, As[0][B//2:])
        loss = loss + 0.5 * HZ * args.depth_distill_weight * distill
    if alignments and not args.acp:
        # Sum over time and average over the entire batch, with zero cost on tracker slots.
        mse = torch.stack(alignments)
        loss = loss + 0.5 * args.velocity_align * mse.sum()
        VELOCITY_DIAG.copy_(mse.detach().mean())
    if args.acp_dual_encoder:
        latent_sum = torch.stack(acp_alignments).sum() if acp_alignments else r.new_zeros(())
        contact_rows = ~use_reference
        ref_count = use_reference.sum().clamp_min(1)
        contact_count = contact_rows.sum().clamp_min(1)
        # V5 averages only the second branch. Preserve the G replay lane assignment.
        loss = loss + 0.5 * args.acp_latent_weight * latent_sum / (contact_count if args.acp_v5 else B)
        ACP_DUAL_DIAG.copy_(torch.stack((latent_sum.detach() / (HZ * contact_count),
                                        use_reference.float().mean(),
                                        (r_sum * use_reference).sum() / (ref_count * HZ * STEP_MAX),
                                        (r_sum * contact_rows).sum() / (contact_count * HZ * STEP_MAX))))
    if args.sil > 0:
        G_rec, rec_ok, a_rec = real_returns(s, xi_n)
        with torch.no_grad():
            if args.velocity:
                # Replay starts are shared, but self-imitation must target the same controller.
                tracker = (s["env"] % 2 == 0) if args.depth else (s["env"] < args.num_envs // 2)
                rec_ok = rec_ok * (tracker == (torch.arange(B, device=dev) < B // 2))
            A = (G_rec - V(critic_input_c(S0, s["f"], xi_n, g0))) * rec_ok
            SIL_DIAG[0].copy_((A > 0).float().sum() / rec_ok.sum().clamp(min=1))
            wgt = torch.clamp(A / (A.abs().mean() + 1e-6), 0, args.sil_wmax)
        l_sil = (wgt * (((As[0] - a_rec) * ALPHA) ** 2).mean(-1)).mean()
        loss = loss + args.sil * l_sil
        SIL_DIAG[1].copy_(l_sil.detach())
    if args.kp_aux > 0:
        q_hat = pi.aux(pi.latent(o_hist0, G_all[0]))
        l_kp = ((q_hat - (motion.future_joints(s["f"], K) - Q0).flatten(1)) ** 2).mean()
        loss = loss + args.kp_aux * l_kp
        KP_DIAG[0].copy_(l_kp.detach().sqrt())
    if future_motion is not None:
        # The same noisy, real history and contact command as the first imagined action.
        with torch.no_grad():
            _, features = pi.contact_features(*acp.actor_inputs(o_hist0, S0, s["f"]))
        future_loss, diagnostics = future_motion(pi, features, g0)
        loss = loss + args.acp_future_weight * future_loss
        future_stats.add_(diagnostics / args.pi_chunks)
    if GC_ON:
        for St in Ss[:-1]:
            for x in St:
                x.retain_grad()
    (loss if args.pi_chunks == 1 else loss / args.pi_chunks).backward()
    if GC_ON:
        gc_T, gc_m = value_grad_targets(Ss, r, d, c_t, v_boot, S_all, f_all, A_flat, Ap_flat)
    CS.update(S0=S0, Ss=[tuple(x.detach() for x in St) for St in Ss], f0=s["f"], Fs=Fs, G_all=G_all, xi_n=torch.stack(scenes) if args.passive_door else xi_n,
              rews=rews, dones=dones, gc=(gc_T, gc_m) if GC_ON else None)
    return loss.detach(), (r_sum / HZ / STEP_MAX).mean(), c.mean().detach()


def policy_step():
    opt_pi.zero_grad(set_to_none=True)
    if dagger_mode:
        dagger_stats.zero_()
    if future_motion is not None:
        future_stats.zero_()
    metrics, batches = [], []
    for _ in range(args.pi_chunks):
        metrics.append(policy_chunk())
        if args.pi_chunks > 1:
            batches.append(dict(CS, alignment=VELOCITY_DIAG.clone(), flat=PI_FLAT_SHARE.clone(),
                                acp_dual=ACP_DUAL_DIAG.clone()))
    if batches:
        # Preserve the full time-major critic batch and perform only one optimizer and EMA step.
        VELOCITY_DIAG.copy_(torch.stack([b["alignment"] for b in batches]).mean())
        ACP_DUAL_DIAG.copy_(torch.stack([b["acp_dual"] for b in batches]).mean(dim=0))
        PI_FLAT_SHARE.copy_(torch.stack([b["flat"] for b in batches]).mean())
        if dagger_mode:
            CS["reference"] = torch.cat([b["reference"] for b in batches])
        for key in ("f0","xi_n"):
            dim = 1 if args.passive_door and key=="xi_n" else 0
            CS[key] = torch.cat([b[key] for b in batches],dim)
        for key in ("G_all","rews","dones"):
            CS[key] = torch.cat([b[key] for b in batches],1)
        CS["S0"] = tuple(torch.cat(xs) for xs in zip(*(b["S0"] for b in batches)))
        CS["Fs"] = [torch.cat(xs) for xs in zip(*(b["Fs"] for b in batches))]
        CS["Ss"] = [tuple(torch.cat(xs) for xs in zip(*states)) for states in zip(*(b["Ss"] for b in batches))]
        if stage3:
            CS["goal_data"] = tuple(torch.cat(values, 1) for values in zip(*(b["goal_data"] for b in batches)))
    if dagger_mode:
        # A large student error must not shrink the teacher gradient, or vice versa.
        norms = torch.stack([nn.utils.clip_grad_norm_(actor.parameters(), 1.) for actor in (pi.teacher, pi.student)])
        dagger_stats[2:].copy_(norms)
        gn = norms.norm()
    else:
        gn = nn.utils.clip_grad_norm_(policy_modules.parameters(), 1.0)
    if args.pi_clip_value > 0:
        nn.utils.clip_grad_value_(policy_modules.parameters(), args.pi_clip_value)
    gated_step(opt_pi, gn)
    if pi_avg is not None:
        if int(pi_avg.n_averaged) > 0:
            ema_update()
        else:
            pi_avg.update_parameters(pi)
    set_requires_grad(wm, True)
    set_requires_grad(critic, True)
    loss,reward,survival = metrics[0] if len(metrics)==1 else (torch.stack(xs).mean() for xs in zip(*metrics))
    return loss,reward,gn.detach(),survival


def critic_fit():
    """GAE(lambda) targets over the imagined transitions of the last policy step; minibatch fit of the critic."""
    S0, Ss, Fs, G_all, xi_n, rews, dones = (CS[k] for k in ("S0", "Ss", "Fs", "G_all", "xi_n", "rews", "dones"))
    B = S0[0].shape[0]
    v_loss = torch.zeros(())
    with torch.no_grad():
        S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i] for St in Ss])), 0).flatten(0, 1) for i in range(6))
        f_c = torch.cat((CS["f0"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
        g_c = G_all.flatten(0, 1)
        xi_c = (xi_n if args.passive_door else xi_n.unsqueeze(0).expand(HZ + 1, -1, -1)).flatten(0, 1)
        X = critic_input_c(S_c, f_c, xi_c, g_c).view(HZ + 1, B, -1)
        if dagger_mode:
            X = dagger.with_branch(X, CS["reference"].expand(HZ + 1, -1))
    if not planner_only:
        critic.norm.update(X)
    with torch.no_grad():
        if args.v_clip > 0:
            v_raw = critic(X)
            V_SAT.mul_(0.98).add_(0.02 * (v_raw.abs() > args.v_clip).float().mean())
        if args.v_clip_raw:
            targets = _clip_v(gae_targets_c(v_raw, rews, dones))
        else:
            targets = gae_targets_c(V(X), rews, dones)  # (H, B)
    Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
    if planner_only:
        return (critic_loss_c(Xf, Yf).detach(),)
    n = Xf.shape[0]
    mb = n // args.critic_minibatches
    if GC_ON:
        gc_T, gc_m = CS["gc"]
        gc_scale = _gc_scale(S_c, B)
        gc_S = tuple(x[B : HZ * B] for x in S_c)  # S_1 .. S_{H-1}
        gc_f, gc_xi, gc_g = f_c[B : HZ * B], xi_c[B : HZ * B], g_c[B : HZ * B]
    for ep in range(args.critic_epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(args.critic_minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            v_loss = critic_loss_c(Xf[idx], Yf[idx])
            v_tot = v_loss
            if GC_ON and ep < args.v_gcons_epochs:
                gi = torch.randint(0, gc_m.shape[0], (min(args.v_gcons_n, gc_m.shape[0]),), device=dev)
                sur, gc_err, gc_cos, gc_den = gcons_loss(tuple(x[gi] for x in gc_S), gc_f[gi], gc_xi[gi], gc_g[gi],
                                                 tuple(x[gi] for x in gc_T), gc_m[gi], gc_scale)
                v_tot = v_tot + args.v_gcons * sur
                GC_DIAG[0].copy_(gc_err), GC_DIAG[1].copy_(gc_cos), GC_DIAG[2].copy_(gc_den)
            opt_v.zero_grad(set_to_none=True)
            v_tot.backward()
            vgn = nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            if args.v_guard > 0:  # skip a minibatch step whose loss is far above its running mean (or not finite)
                l = v_loss.detach()
                ok = torch.isfinite(l) & torch.isfinite(vgn) & ((V_EMA <= 0) | (l < args.v_guard * V_EMA))
                V_SKIP.add_((~ok).float())
                V_EMA.copy_(torch.where(ok, torch.where(V_EMA > 0, 0.99 * V_EMA + 0.01 * l, l), V_EMA))
                opt_v.gflat.copy_(torch.where(ok, opt_v.gflat, 0.0))
                opt_v.step(ok=ok)
            else:
                opt_v.step()
    return (v_loss.detach(),)


def policy_update():
    if planner_only:
        # Read-only diagnostics on one replay microbatch. All learning in these
        # runs is in PostTask.learn_planner, including the H6 model return.
        with torch.no_grad():
            pl, ir, surv = policy_chunk()
            (vl,) = critic_fit()
            return pl, vl, ir, torch.zeros_like(pl), surv
    pl, ir, gn, surv = policy_step()
    (vl,) = critic_fit()
    if stage3:
        post.fit_goal(CS["goal_data"], gae_targets_c)
    return pl, vl, ir, gn, surv


# ------------------------------------------------------------------------------------------------
sim_cfg = make_sim(robot)
# the simulator wrapper calls these once per control step in eager mode otherwise (FK + rotations: thousands of kernels)
mdp.reward, mdp.termination, mdp.obs = torch.compile(mdp.reward), torch.compile(mdp.termination), torch.compile(mdp.obs)
motion.goal = torch.compile(motion.goal)
if post_training:
    # Limit backward fusion across the two reward paths. The monolithic
    # Stage 3 reduction exceeds Triton's code-generation limits on Ampere.
    post.imag_reward = torch.compile(post.paper.imagination, options={"max_fusion_size": 12}
                                     if stage3 or h_study in ("H4", "H5", "H7") else None)
    post.paper.reward = torch.compile(post.paper.reward)
elif args.acp_paper_reward:
    acp.paper.reward = torch.compile(acp.paper.reward)
elif args.acp and not args.acp_v5:
    acp.reward = torch.compile(acp.reward)
if args.acp_episode_csi and RESUME_CTRL is not None:
    acp.phase.copy_(RESUME_CTRL["acp_lane_phase"])
env = TrackingSim(sim_cfg, args.num_envs, robot, motion, mdp, dev, gamma=args.gamma, fail_reset=args.fail_reset,
                  div_k=args.div_k, div_tau=args.div_tau, terrain_flat_split=args.terrain_flat_split, soma_envs=args.soma_envs,
                  uniform_bins=args.uniform_bins, stair_split=args.stair_split,
                  max_episode_steps=int(motion.clip_len.max()) if post_training else 1000 if args.acp else 500)
if args.terrain_flat_split:
    print(f"terrain_flat_split: {args.num_envs // 2} flat + {args.num_envs // 2} terrain environments; "
          f"{int((~motion.clip_has_terrain).sum())} flat + {int(motion.clip_has_terrain.sum())} terrain clips", flush=True)
if xy_goal and not stage3:
    from collections import Counter
    sampled = Counter("mm" if motion.names[i].startswith("zz_h_") else motion.names[i].split("__")[0]
                      for i in motion.clip_id[env.f].tolist())
    print("ACP initial environments (flat, box58, stairs_up, stairs_down, sit)",
          [sum(v for k, v in sampled.items() if k.startswith(prefix))
           for prefix in ("mm", "box58", "stairs_up", "stairs_down", "sit")], flush=True)
if args.stair_split:
    actual = motion.terrain_boxes[motion.clip_id[env.f], :, 2].gt(-9).sum(-1).clamp_max(2)
    assert torch.equal(actual, env.reset_pools.env_group)
    print("Initial environments (flat, box58, stairs)", torch.bincount(actual).tolist(), flush=True)
if args.soma_envs:
    clips = motion.clip_id[env.f]
    counts = [int(mask[clips].sum()) for mask in
              (~(motion.clip_soma | motion.clip_has_terrain), motion.clip_soma, motion.clip_has_terrain)]
    print("Initial environments (MM, SOMA, terrain)", counts, flush=True)
    assert counts == [args.num_envs // 2 - args.soma_envs, args.soma_envs, args.num_envs // 2]
env.set_act_lag(*ACT_LAG)
dr_report = {"motor_dr": args.motor_dr, "push_interval_s": args.push_interval,
             "push_velocity": args.push_velocity if env.push_enabled else None, "xi_dim": layout.dim}
if args.motor_dr:
    rand, model = env.randomizer, env.sim.model
    for name in ("kp", "kd", "armature"):
        values = env.xi[:, layout.slices[name]]
        dr_report[name + "_scale_min_max"] = [float(values.min()), float(values.max())]
    dr_report["armature_startup"] = robot.dr.armature_startup
    actual_kp = (model.actuator_gainprm[:, rand.pd_ctrl_ids, 0]
                 / env.sim.get_default_field("actuator_gainprm")[rand.pd_ctrl_ids, 0])
    actual_kd = (model.actuator_biasprm[:, rand.pd_ctrl_ids, 2]
                 / env.sim.get_default_field("actuator_biasprm")[rand.pd_ctrl_ids, 2])
    assert torch.allclose(actual_kp, env.xi[:, layout.slices["kp"]])
    assert torch.allclose(actual_kd, env.xi[:, layout.slices["kd"]])
    dr_report["pd_context_matches_model"] = True
with open(os.path.join(args.log_dir, "domain_randomization.json"), "w") as stream:
    json.dump(dr_report, stream, indent=2)
CKPT_AT = {int(x) for x in args.ckpt_at.split(",") if x}
PROFILE = os.environ.get("PM_PROFILE") == "1"  # time the physics substep and the phases of an iteration
PROF_T = {"collect": 0.0, "wm": 0.0, "pi": 0.0, "n": 0}
if PROFILE:
    for k in range(220):
        if k == 20:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        env.scene.write_data_to_sim()
        env.sim.step()
        env.scene.update(1.0 / 200)
    torch.cuda.synchronize()
    print(f"profile: physics substep {1000 * (time.perf_counter() - t0) / 200:.2f} ms for {args.num_envs} worlds "
          f"(write_data_to_sim + sim.step + scene.update)", flush=True)
if INIT_BINS is not None:  # --resume: the checkpoint's reset-sampler statistics (episodes already running keep their start)
    if args.acp:
        acp.progress.copy_(RESUME_CTRL["acp_phase"])
    env.bin_G.copy_(INIT_BINS["bin_G"]), env.bin_fail.copy_(INIT_BINS["bin_fail"]), env.bin_w_avg.copy_(INIT_BINS["bin_w_avg"])
ALLOC = None
if args.reset_alloc != "none" or args.start_alloc != "none":
    from partymimic.mdp import MAX_STEP_REWARD
    from partymimic.spot import Cover

    ALLOC = Cover(motion, dev, motion.names, prior=args.motion_prior, m=args.cover_m, cap=args.cover_cap,
                  maint=args.cover_maint, decay=args.cover_decay, win=args.cover_win, start=args.cover_start,
                  use_prior=bool(args.cover_prior), seed=args.seed, n_clusters=args.cover_clusters,
                  seg=args.alloc_seg, r_max=MAX_STEP_REWARD, floor_bins=env.div_p)
    top = ALLOC.prior.argsort(descending=True)[:5].tolist()
    env.alloc, env.alloc_lambda = ALLOC, (args.alloc_lambda if args.reset_alloc == "lp" else 0.0)
    env.alloc_last = bool(args.alloc_last)
    print(f"allocation: {ALLOC.U} clusters of {ALLOC.G} groups (segments of <= {args.alloc_seg} bins), feasible share "
          f"{ALLOC.feasible_share:.3f}, {ALLOC.n_missing} clips without prior; top {args.cover_m} at <= {args.cover_cap:.0%}, "
          f"keep {args.cover_maint} x peak; resets {args.reset_alloc} (lambda {env.alloc_lambda}), starts "
          f"{args.start_alloc}; best prior: " + "; ".join(ALLOC.unit_names[u] for u in top), flush=True)  # fmt: skip
    if RESUME_CTRL is not None and "alloc" in RESUME_CTRL:
        ALLOC.load_state_dict(RESUME_CTRL["alloc"])
buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, J, layout.dim, support_sites=27 if stage3 else 9 if args.acp else 0)
if post_training:
    post.bind(env, buffer)
    if h_study in ("H6", "H7"):
        from partymimic.acp.h_guidance import PlannerGuidance
        post.guidance = PlannerGuidance(post, wm, sample_valid_starts, capture=Graphed)
obs_hist = torch.zeros(args.num_envs, Hh, mdp.obs_dim, device=dev)


CG = {"calls": 0}  # the collection step: static tensors and the graph


@torch.no_grad()
def _collect_core():
    """One collection step incl. the episode ends (bin statistics, masked resets), on the static tensors of CG (the
    body of the collection graph)."""
    o = env.observe()
    fresh = env.ep_step == 0
    oh = CG["obs_hist"]
    oh_new = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(oh), torch.cat((oh[:, 1:], o.unsqueeze(1)), 1))
    if post_training and post.building_stage1:
        post.stage1_step(env, oh_new)
        oh.copy_(oh_new)
        for name in ("f", "ep_step", "a_prev"):
            CG[name].copy_(getattr(env, name))
            setattr(env, name, CG[name])
        return {}
    if not post_training and not dagger_mode:
        pi.obs_norm.update(o)
    if not args.acp:
        g = motion.goal(env.f, K)
        pi.goal_norm.update(g)
    if post_training:
        a = post.collect(env, oh_new)
    elif dagger_mode:
        state = env.state()
        a = pi.collect(action_replay, *acp.actor_inputs(oh_new, state, env.f), svm_goal(motion, env.f, state))
    elif args.acp_dual_encoder:
        g = svm_goal(motion, env.f, env.state()) if args.acp_svm_goal else motion.goal(env.f, K)
        if args.acp_v5:
            pi.goal_norm.update(g)
            ref_input = g if args.acp_v5_ref_contacts else pi.encode(g)
        else:
            pi.reference_norm.update(g)
            ref_input = g
        a, _ = pi.mixed(*acp.actor_inputs(oh_new, env.state(), env.f), ref_input, reference_lanes(env.all_env_ids))
    elif args.acp:
        a = acp.act(pi, oh_new, env.state(), env.f)
    elif args.depth:
        state = env.state()
        if args.depth_zero_terrain:
            image = CG["depth"]
        elif args.depth_cnn:
            frame = pack_camera(state[0][1::2],state[1][1::2],state[4][1::2])
            if args.passive_door:
                frame = torch.cat((frame,env.xi[1::2,-terrain.XI_DIM:-terrain.XI_DIM+14]), -1)
            feed,jitter = CG["feed"], CG["jitter"]
            feed.copy_(torch.where(fresh[1::2,None,None],frame[:,None],torch.cat((feed[:,1:],frame[:,None]),1)))
            jitter.copy_(torch.where(fresh[1::2,None],torch.rand_like(jitter)*2-1,jitter))
            image = depth_camera.read(feed,env.xi[1::2],jitter)
        else:
            current = depth_camera.observe((state[0][1::2], state[1][1::2]), env.xi[1::2])
            image = torch.where(fresh[1::2, None, None], current, CG["depth"])
            CG["depth"].copy_(current)
        a, _ = pi.visual(oh_new, pi.encode(g[::2]), depth_control(state, env.f), image, collect=True)
    elif args.velocity:
        a, _ = pi.mixed(oh_new, pi.encode(g[:args.num_envs//2]), motion.velocity_command[env.f])
    else:
        a = pi(oh_new, g)
    a = torch.clamp(a + args.action_noise * torch.randn_like(a), -20, 20)
    out = env.step_core(a)
    buffer.add_device(out)
    S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
    if not planner_only:
        wm_in, wm_out, wm_inc = wm_norm_data_c(S0, S1, out["a"], out["a_prev"], out["xi"])
        wm.in_norm.update(wm_in)
        wm.out_norm.update(wm_out)
        wm.inc_norm.update(wm_inc)
    oh.copy_(oh_new)
    # the simulator wrapper rebinds these per step: copy them back into the static tensors the graph reads
    CG["f"].copy_(env.f), CG["ep_step"].copy_(env.ep_step), CG["a_prev"].copy_(env.a_prev)
    env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    core = {"done": out["done"], "term": out["term"], "f": out["f"], "r_mean": out["r"].mean() / STEP_MAX}
    if args.velocity:
        n = args.num_envs // 2
        tracker, visual = (slice(None, None, 2), slice(1, None, 2)) if args.depth else (slice(n), slice(n, None))
        core["tracker_rew"] = out["r"][tracker].mean() / 0.1
        core["velocity_rew"] = out["r"][visual].mean() / 0.1
        core["velocity_falls"] = out["term"][visual].float().mean()
    if terrain_stats:
        flat = ~motion.clip_has_terrain[motion.clip_id[out["f"]]]
        if stage3:
            flat = torch.where(post.goal_mask, post.goals.kind == 0, flat)
        core["flat_share"] = flat.float().mean()
        for name, group in (("flat", flat), ("terrain", ~flat)):
            core[name + "_reward"] = (out["r"] * group).sum() / group.sum().clamp_min(1) / STEP_MAX
            core[name + "_term"] = (out["term"] & group).float().sum()
            core[name + "_done"] = (out["done"] & group).float().sum()
    if ALLOC is not None:
        ALLOC.observe(out["f"], out["r"], out["term"])
    out = env.step_tail_masked(out)  # writes f, ep_step, a_prev in place
    if post_training:
        post.reset(env, out["done"])
    n = out["n_done"]
    nan = torch.full((), float("nan"), device=dev)
    core.update(ep_len=torch.where(n > 0, out["ep_len_sum"] / n.clamp(min=1), nan),
                ep_ret=torch.where(n > 0, out["ep_ret_norm_sum"] / n.clamp(min=1), nan),
                term_sum=out["term"].float().sum(), done_sum=n)  # fmt: skip
    return core


@torch.no_grad()
def collect_graphed_step():
    import warp as wp
    from mjlab.sim.sim_data import TorchArray

    global obs_hist
    if CG["calls"] == 0:
        if args.depth_cnn and not args.depth_zero_terrain:
            CG["feed"] = torch.zeros(args.num_envs//2,5,12+J+14*int(args.passive_door),device=dev)
            CG["jitter"] = torch.zeros(args.num_envs//2,7,device=dev)
        elif args.depth:
            CG["depth"] = torch.zeros(args.num_envs//2, *depth_camera.shape, device=dev)
        CG.update(obs_hist=obs_hist.clone(), f=env.f.clone(), ep_step=env.ep_step.clone(), a_prev=env.a_prev.clone())
        env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    CG["calls"] += 1
    if CG["calls"] <= 3:  # warmup on the default stream (Warp's own stream orders with it implicitly)
        out = _collect_core()
    elif "graph" not in CG:
        torch.cuda.synchronize()
        t0 = time.time()
        CG["graph"] = torch.cuda.CUDAGraph()
        # mjlab writes simulator arrays on Warp's stream and launches Warp's own step graph, neither of which may enter a
        # torch capture: write on the capture stream, launch the step's kernels (Warp's capture_while solver loop becomes a
        # conditional node of this graph)
        setitem, env.sim.use_cuda_graph = TorchArray.__setitem__, False
        TorchArray.__setitem__ = lambda self, idx, value: self._tensor.__setitem__(idx, value)
        try:
            with torch.cuda.graph(CG["graph"], capture_error_mode="thread_local"):
                ws = wp.stream_from_torch(torch.cuda.current_stream())
                with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        CG["out"] = _collect_core()
                    finally:
                        CG["wp_graph"] = wp.capture_end(stream=ws)  # keep: it holds the captured kernels' modules
        finally:
            TorchArray.__setitem__, env.sim.use_cuda_graph = setitem, True
        torch.cuda.synchronize()
        print(f"cuda_graph: captured one collection step in {time.time() - t0:.1f} s", flush=True)
        CG["graph"].replay()  # the capture itself does not run the step
        out = CG["out"]
    else:
        CG["graph"].replay()
        out = CG["out"]
    if not (post_training and post.building_stage1):
        buffer.advance_host()
    obs_hist = CG["obs_hist"]
    return out


@torch.no_grad()
def collect(n_steps: int, stats: dict):
    global sim_steps
    for _ in range(n_steps):
        core = collect_graphed_step()
        if post_training:
            post.collected()
        sim_steps += args.num_envs
        stats["r"].append(core["r_mean"].clone())
        if args.velocity:
            for key in ("tracker_rew", "velocity_rew", "velocity_falls"):
                stats.setdefault(key, []).append(core[key].clone())
        # every step appends; steps without an ended episode carry NaN means (skipped in the log)
        for k_s, k_c in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"), ("term", "term_sum"), ("done", "done_sum")):
            stats[k_s].append(core[k_c].clone())
        if terrain_stats:
            for key in ("flat_share", "flat_reward", "terrain_reward", "flat_term", "terrain_term", "flat_done", "terrain_done"):
                stats.setdefault(key, []).append(core[key].clone())


print(f"domain_randomization: motor_dr={args.motor_dr}, push_interval={args.push_interval}, "
      f"push_velocity={args.push_velocity if env.push_enabled else None}, xi_dim={layout.dim}", flush=True)
# the replay buffer keeps its fill level on the device, so the captured sampling follows it: capture at once
buffer.use_device_ptr(device_size=True)


def _to_device(obj, d: str):
    """A shallow copy of obj with its tensor attributes (and lists / tuples of tensors) on device d."""
    out = copy.copy(obj)
    for k, v in vars(obj).items():
        if torch.is_tensor(v):
            setattr(out, k, v.to(d))
        elif isinstance(v, (list, tuple)) and v and all(torch.is_tensor(x) for x in v):
            setattr(out, k, type(v)(x.to(d) for x in v))
    return out


def wire_dtypes(m: nn.Module, tensors: list) -> list:
    """--pipeline: the dtype each tensor crosses between the GPUs in: bf16 for the Linear weights and biases when the MLPs
    run under bf16 autocast (they only enter its bf16 matmuls, so the receiver computes the same), else their own."""
    lin = {id(p) for mod in m.modules() if isinstance(mod, nn.Linear) for p in mod.parameters(recurse=False)}
    bf16 = networks.AMP_DTYPE == torch.bfloat16
    return [torch.bfloat16 if bf16 and id(t) in lin else t.dtype for t in tensors]


_pad8 = lambda n: -n % 8  # noqa: E731  (every part starts 8-byte aligned, so it can be viewed as its dtype)


def pack(tensors: list, wire: list) -> torch.Tensor:
    parts = []
    for t, w in zip(tensors, wire):
        b = t.detach().to(w).reshape(-1).view(torch.uint8)
        parts += [b, b.new_zeros(_pad8(b.numel()))]
    return torch.cat(parts)


@torch.no_grad()
def unpack(b: torch.Tensor, tensors: list, wire: list):
    """Copy the bytes b (from pack) into tensors."""
    o = 0
    for t, w in zip(tensors, wire):
        n = t.numel() * w.itemsize
        t.copy_(b[o : o + n].view(w).view(t.shape))
        o += n + _pad8(n)


class Link:
    """--pipeline: a message from one GPU to the other through pinned host memory, on side streams of both GPUs, so the
    transfer overlaps both GPUs' work (no peer access between the GPUs; the PCIe link of one can be narrow)."""

    def __init__(self, src: str, dst: str):
        self.src, self.dst = src, dst
        self.s_src, self.s_dst = torch.cuda.Stream(src), torch.cuda.Stream(dst)
        self.host = self.buf = None
        self.arrived, self.consumed = torch.cuda.Event(), torch.cuda.Event()
        self.pending = None  # the size and metadata of a message sent and not yet received

    def send(self, b: torch.Tensor, meta=None):
        """b: uint8 on the source GPU, written by its current stream."""
        n = b.numel()
        if self.host is None or self.host.numel() < n:
            torch.cuda.synchronize(self.src), torch.cuda.synchronize(self.dst)
            self.host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
            self.buf = torch.empty(n, dtype=torch.uint8, device=self.dst)
        self.s_src.wait_stream(torch.cuda.current_stream(self.src))
        self.s_src.wait_event(self.arrived)  # the host buffer is free once the last message left it
        b.record_stream(self.s_src)
        with torch.cuda.stream(self.s_src):
            self.host[:n].copy_(b, non_blocking=True)
        self.s_dst.wait_stream(self.s_src)
        self.s_dst.wait_event(self.consumed)  # the destination buffer is free once the last message was read
        with torch.cuda.stream(self.s_dst):
            self.buf[:n].copy_(self.host[:n], non_blocking=True)
            self.arrived.record()
        self.pending = (n, meta)

    def recv(self, read):
        """read(bytes, meta) on the destination GPU's current stream, after the last message arrived; False if none."""
        if self.pending is None:
            return False
        n, meta = self.pending
        self.pending = None
        torch.cuda.current_stream(self.dst).wait_event(self.arrived)
        read(self.buf[:n], meta)
        self.consumed.record(torch.cuda.current_stream(self.dst))
        return True


LEARNER_FNS = ("sample_valid_starts", "real_returns", "_imag_step", "_imag_goals", "_reward_term", "_critic_input",
               "_critic_loss", "_gae_targets", "_gc_coords", "_gc_scale", "value_grad_targets", "gcons_loss",
               "gated_step", "ema_update", "policy_chunk", "policy_step", "critic_fit")  # fmt: skip


def learner_namespace():
    """--pipeline: the policy update's functions rebound to globals that name the learner GPU's copies of the world
    model, replay buffer, motion library and MDP (and the trained policy pi_l as pi); the collection and the world-model
    update keep this module's objects on cuda:0."""
    import types

    kin_l = Kinematics(robot, ldev)
    motion_l = _to_device(motion, ldev)
    motion_l.__dict__.pop("goal", None)  # the compiled method of the actor's copy
    motion_l.device = ldev
    motion_l.goal = torch.compile(motion_l.goal)
    mdp_l = _to_device(mdp, ldev)
    for k in ("reward", "termination", "obs"):
        mdp_l.__dict__.pop(k, None)
    mdp_l.kin, mdp_l.motion = kin_l, motion_l
    buffer_l = ReplayBuffer(args.buffer_steps, args.num_envs, ldev, J, layout.dim)
    buffer_l.use_device_ptr(device_size=True)
    L = dict(globals())
    L.update(pi=pi_l, Q0=Q0.to(ldev), wm=copy.deepcopy(wm).to(ldev), buffer=buffer_l, motion=motion_l, mdp=mdp_l, kin=kin_l,
             normalize_xi=_to_device(layout, ldev).normalize, dev=ldev)  # fmt: skip
    for name in LEARNER_FNS:
        f = globals()[name]
        inner = getattr(f, "__wrapped__", None)  # @torch.no_grad()
        g = inner or f
        g = types.FunctionType(g.__code__, L, name, g.__defaults__, g.__closure__)
        L[name] = torch.no_grad()(g) if inner is not None else g
    for name in ("imag_step", "reward_term", "critic_input_c", "gae_targets_c", "critic_loss_c"):
        L[name] = torch.compile(L[{"critic_input_c": "_critic_input", "gae_targets_c": "_gae_targets",
                                   "critic_loss_c": "_critic_loss"}.get(name, "_" + name)])  # fmt: skip
    return L


class Pipe:
    """--pipeline: in iteration k the actor (cuda:0) collects with the policy of update k - 1 and fits the world model,
    while the learner (cuda:1) updates the policy on the transitions and world model of iteration k - 1. Messages: the
    actor's new transitions, world model and observation / goal statistics to the learner; the policy to the actor, sent
    between the policy step and the critic fit."""

    def __init__(self, L: dict):
        self.buf_l, wm_l = L["buffer"], L["wm"]
        a_t = list(wm.parameters()) + list(wm.buffers()) + list(pi.buffers())
        self.a_src, self.a_dst = a_t, list(wm_l.parameters()) + list(wm_l.buffers()) + list(pi_l.buffers())
        self.a_wire = wire_dtypes(wm, list(wm.parameters())) + [t.dtype for t in a_t[len(list(wm.parameters())):]]
        self.p_src, self.p_dst = list(pi_l.parameters()), list(pi.parameters())
        self.p_wire = wire_dtypes(pi_l, self.p_src)
        self.to_l, self.to_a = Link(dev, ldev), Link(ldev, dev)

    def _actor_msg(self, n: int) -> torch.Tensor:
        """The n rows the actor wrote last, its world model and statistics, as bytes on cuda:0."""
        rows = (torch.arange(n, device=dev) + (buffer.ptr - n)) % buffer.T
        parts = []
        for x in buffer.data.values():
            b = x.index_select(0, rows).reshape(-1).view(torch.uint8)
            parts += [b, b.new_zeros(_pad8(b.numel()))]
        return torch.cat(parts + [pack(self.a_src, self.a_wire)])

    def _read_actor(self, b: torch.Tensor, meta):
        n, ptr, size = meta
        bl = self.buf_l
        rows = (torch.arange(n, device=ldev) + (ptr - n)) % bl.T
        o = 0
        for x in bl.data.values():
            k = n * x[0].numel() * x.element_size()
            x.index_copy_(0, rows, b[o : o + k].view(x.dtype).view(n, *x.shape[1:]))
            o += k + _pad8(k)
        unpack(b[o:], self.a_dst, self.a_wire)
        bl.ptr_t.fill_(ptr), bl.size_t.fill_(size)
        bl.ptr, bl.size = ptr, size

    def send_actor(self, n: int):
        n = min(n, buffer.T)
        self.to_l.send(self._actor_msg(n), (n, buffer.ptr, buffer.size))

    def recv_actor(self):
        with torch.cuda.device(ldev):
            self.to_l.recv(self._read_actor)

    def sync_actor(self, n: int):
        """The same message, copied at once (the warmup's transitions do not fit the links' buffers)."""
        n = min(n, buffer.T)
        self._read_actor(self._actor_msg(n).to(ldev), (n, buffer.ptr, buffer.size))
        torch.cuda.synchronize(ldev)

    def send_pi(self):
        with torch.cuda.device(ldev):
            self.to_a.send(pack(self.p_src, self.p_wire))

    def recv_pi(self):
        self.to_a.recv(lambda b, _: unpack(b, self.p_dst, self.p_wire))


wm_update_g = Graphed(wm_update, lambda: True)
_ready = lambda: int(pi_avg.n_averaged if pi_avg is not None else 1) > 0  # noqa: E731
if args.pipeline:
    PL = learner_namespace()
    PIPE = Pipe(PL)
    policy_step_g = Graphed(PL["policy_step"], _ready)
    # the critic fit reads the policy step's tensors: static once that step is a graph
    critic_fit_g = Graphed(PL["critic_fit"], lambda: policy_step_g.graph is not None)
else:
    policy_update_g = Graphed(policy_update, _ready)


stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
if post_training and post.building_stage1:
    startup_report("frozen Stage 1 contact rollouts")
    post.build_stage1_replay(env, collect_graphed_step)
    torch.cuda.synchronize()
    CG.clear()  # discard the teacher graph before capturing normal collection
    CG["calls"] = 0
    obs_hist = torch.zeros_like(obs_hist)
startup_report("replay warmup")
collect(args.warmup_steps, stats)  # the replay buffer is not checkpointed, so a resumed run refills it too
if args.pipeline:
    PIPE.sync_actor(args.warmup_steps)
log_path = os.path.join(args.log_dir, "train_log.csv")
log_f = open(log_path, "a")
if start_it == 0:
    log_f.write("iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr"
                ",pi_lr,pi_mult,nonfinite" + (",wm_skip,v_skip" if args.wm_guard > 0 or args.v_guard > 0 else "")
                + (",v_sat" if args.v_clip > 0 else "")
                + (",al_ent,al_top1,al_n_on,al_n_cool,al_noise" if ALLOC is not None else "")
                + (",flat_env_share,flat_sim_rew,terrain_sim_rew,flat_term_frac,terrain_term_frac,pi_flat_share"
                   if terrain_stats else "") + (",push_events" if env.push_enabled else "")
                + (",acp_phase,acp_wm_aux,hand_ref,hand_real,hand_both" if args.acp else "")
                + (",csi_pass,csi_done,csi_min,csi_max,csi_before_half" if args.acp_episode_csi else "")
                + (",acp_latent_mse,acp_reference_share,acp_reference_imag_rew,acp_contact_imag_rew" if args.acp_dual_encoder else "")
                + (",teacher_share,teacher_imag_rew,student_imag_rew,dagger_loss,dagger_action_rmse,teacher_gradnorm,student_gradnorm,dagger_writes" if dagger_mode else "")
                + (",future_loss,future_q_rmse,future_qd_rmse" if future_motion is not None else "")
                + (",tracker_rew,velocity_rew,velocity_falls_per_step,velocity_latent_mse" if args.velocity else "") + "\n")  # fmt: skip
    log_f.flush()
LOG_EXTRA = "pi_lr" in open(log_path).readline()  # lr = base LR; pi_lr = policy LR (x pi_mult)
LOG_SKIP = "wm_skip" in open(log_path).readline()
LOG_VSAT = "v_sat" in open(log_path).readline()
LOG_ALLOC = "al_ent" in open(log_path).readline()
LOG_SPLIT = "flat_env_share" in open(log_path).readline()
LOG_PUSH = "push_events" in open(log_path).readline()
# periodic checkpoints hold only the deployed policy (what the evaluators read) and are written by one background writer
# (a failed write is re-raised in the training loop or at the end, at most 2 queued); last.pt is written at the end
CKPT_POOL, CKPT_PENDING = ThreadPoolExecutor(max_workers=1), []


def ckpt_wait(drain=False):
    while CKPT_PENDING and (drain or CKPT_PENDING[0].done() or len(CKPT_PENDING) > 2):
        CKPT_PENDING.pop(0).result()


def _save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


t_start = time.time() - wall_offset
next_ckpt_s = wall_offset + args.ckpt_minutes * 60
t_log = time.time()
step_acc = 0.0
agg = {"wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": []}
# first iteration with a policy update (after --wm_only_iters); a resumed run is past it
POLICY_START = args.wm_only_iters if (start_it > 0 or args.wm_only_iters == 0) else None
DECAY_AT = [None]  # --lr_decay_ret: iteration of the trigger
if RESUME_CTRL is not None:
    DECAY_AT[0] = RESUME_CTRL["decay_at"]
    print(f"--resume: LR trigger at {DECAY_AT[0]}", flush=True)


for it in range(start_it, args.iterations):
    if it == args.gc_den_ref_it:
        GC_REF_ON.zero_()
    lr = lr_at(it)
    pi_mult = args.pi_lr_mult  # --lr_decay_ret: ramps to 1 after the trigger
    if DECAY_AT[0] is not None:
        pi_mult = args.pi_lr_mult + (1.0 - args.pi_lr_mult) * min(1.0, (it - DECAY_AT[0]) / max(args.lr_decay_len, 1))
    if planner_only or (h_study == "H7" and it < args.acp_h_unlock):
        pi_mult = 0.
    for o in (opt_wm, opt_pi, opt_v):
        for gparam in o.param_groups:
            if torch.is_tensor(gparam["lr"]):
                gparam["lr"].fill_(lr * (pi_mult if o is opt_pi else 1.0))
            else:
                gparam["lr"] = lr * (pi_mult if o is opt_pi else 1.0)
    if ALLOC is not None:
        ALLOC.tick(it)
    if HOOK and it in HOOK_AT:
        exec(open(HOOK).read(), globals())
    step_acc += 1.0 / args.utd
    n = int(step_acc)
    step_acc -= n
    if PROFILE:
        torch.cuda.synchronize()
        _t = time.perf_counter()
    if args.pipeline:
        PIPE.recv_pi()
    if post_training:
        post.schedule(it)
    collect(n, stats)
    if post_training:
        post.update()
    if PROFILE:
        torch.cuda.synchronize()
        PROF_T["collect"] += time.perf_counter() - _t
        _t = time.perf_counter()
    for _ in range(1 if planner_only else args.wm_batches):
        l, e8 = wm_update_g()
    if PROFILE:
        torch.cuda.synchronize()
        PROF_T["wm"] += time.perf_counter() - _t
        _t = time.perf_counter()
    agg["wm"].append(l), agg["wm8"].append(e8)
    if POLICY_START is None and it + 1 >= args.wm_only_iters:
        POLICY_START = args.wm_only_iters
        print(f"policy updates start at iteration {POLICY_START}", flush=True)
        open(os.path.join(args.log_dir, "policy_start.txt"), "w").write(f"{POLICY_START}\n")
    if POLICY_START is not None and it >= POLICY_START:
        n_avg0 = int(pi_avg.n_averaged) if pi_avg is not None else 0
        with torch.cuda.device(ldev):
            if args.pipeline:
                PIPE.recv_actor()
                pl, ir, gn, surv = policy_step_g()
                PIPE.send_pi()
                (vl,) = critic_fit_g()
            else:
                pl, vl, ir, gn, surv = policy_update_g()
        if pi_avg is not None and int(pi_avg.n_averaged) == n_avg0:
            pi_avg.n_averaged += 1  # ema_update (and a graph replay) does not advance the host-side counter
        agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
    elif args.pipeline:
        PIPE.recv_actor()
    if args.pipeline:
        PIPE.send_actor(n)
    if PROFILE:
        torch.cuda.synchronize()
        PROF_T["pi"] += time.perf_counter() - _t
        PROF_T["n"] += 1
        if PROF_T["n"] % args.log_every == 0:
            k = PROF_T["n"]
            print(f"profile it {it + 1}: collect {1000 * PROF_T['collect'] / k:.1f} ms, world model "
                  f"{1000 * PROF_T['wm'] / k:.1f} ms, policy {1000 * PROF_T['pi'] / k:.1f} ms per iteration", flush=True)
            PROF_T.update(collect=0.0, wm=0.0, pi=0.0, n=0)
    if it in (start_it, start_it + 49):
        startup_report(f"iteration {it + 1}")
    if (it + 1) % args.log_every == 0:
        mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
        mean_nn = lambda x: mean([v for v in (float(v) for v in x) if v == v])  # noqa: E731  (NaN = no episode end)
        ips = args.log_every / (time.time() - t_log)
        t_log = time.time()
        wall_h = (time.time() - t_start) / 3600
        term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
        row = [it + 1, wall_h, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]),
               mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean_nn(stats["ep_len"]), mean_nn(stats["ep_ret"]), term_frac, ips, lr]  # fmt: skip
        extra = [lr * pi_mult, float(pi_mult), int(NONFINITE)] if LOG_EXTRA else []
        if LOG_SKIP:
            extra += [int(WM_SKIP), int(V_SKIP)]
        if LOG_VSAT:
            extra += [float(V_SAT)]
        AL_DIAG = ALLOC.diag() if ALLOC is not None else None
        if LOG_ALLOC:
            extra += [AL_DIAG[k] for k in ("ent", "top1", "n_learn", "n_stuck", "noise")]
        if LOG_SPLIT:
            split_terms = [sum(float(v) for v in stats[g + "_term"]) /
                           max(sum(float(v) for v in stats[g + "_done"]), 1) for g in ("flat", "terrain")]
            extra += [mean(stats["flat_share"]), mean(stats["flat_reward"]), mean(stats["terrain_reward"]),
                      *split_terms, float(PI_FLAT_SHARE)]
        if LOG_PUSH:
            extra += [int(env.push_count)]
        if args.acp:
            if args.acp_episode_csi:
                phases = acp.phase[acp.focus]
                acp.progress.copy_(phases.mean())
            extra += [float(acp.progress), float(acp.wm_loss), *acp.diag.tolist()]
            acp.diag.zero_()
            if args.acp_episode_csi:
                extra += [*acp.stats.tolist(), float(phases.min()), float(phases.max()), int((phases < .5).sum())]
                acp.stats.zero_()
            if args.acp_dual_encoder:
                extra += ACP_DUAL_DIAG.tolist()
            if dagger_mode:
                imitation, mse, teacher_gn, student_gn = dagger_stats.tolist()
                extra += [*ACP_DUAL_DIAG[1:].tolist(), imitation, math.sqrt(mse), teacher_gn, student_gn, int(action_replay.writes)]
            if future_motion is not None:
                future_value, q_mse, qd_mse = future_stats.tolist()
                extra += [future_value, math.sqrt(q_mse), math.sqrt(qd_mse)]
        if args.velocity:
            extra += [mean(stats["tracker_rew"]), mean(stats["velocity_rew"]), mean(stats["velocity_falls"]), float(VELOCITY_DIAG)]
        log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row + extra) + "\n")
        deadline = args.lr_decay_by > 0 and it + 1 >= args.lr_decay_by
        if args.lr_decay_ret > 0 and DECAY_AT[0] is None and (row[12] >= args.lr_decay_ret or deadline):
            DECAY_AT[0] = it + 1
            why = f"training return {row[12]:.3f} >= {args.lr_decay_ret}" if row[12] >= args.lr_decay_ret else f"deadline --lr_decay_by {args.lr_decay_by}"
            print(f"--lr_decay_ret: {why} at it {it + 1}: policy LR x{args.pi_lr_mult} -> x1 over {args.lr_decay_len} its", flush=True)
        log_f.flush()
        print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} v {row[6]:.4f} imag_r {row[7]:.3f} surv {row[9]:.3f} "
              f"| sim_r {row[10]:.3f} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} term {term_frac:.2f} | {ips:.2f} it/s"
              + (" | G>V {:.2f} sil {:.4f}".format(*SIL_DIAG.tolist()) if args.sil > 0 else "")
              + (" | gcons err {:.3f} cos {:.3f} den {:.3g}".format(*GC_DIAG.tolist()) if GC_ON else "")
              + (" | kp_aux rms {:.4f}".format(*KP_DIAG.tolist()) if args.kp_aux > 0 else "")
              + (f" | future {future_value:.4f} q {math.sqrt(q_mse):.3f} qd {math.sqrt(qd_mse):.3f}" if future_motion is not None else "")
              + (f" | dagger {imitation:.4f} action_rmse {math.sqrt(mse):.3f} grad {teacher_gn:.3f}/{student_gn:.3f}" if dagger_mode else "")
              + (" | alloc ent {ent:.2f} top {top1:.2f} on {n_learn} cooled {n_stuck}".format(**AL_DIAG) if AL_DIAG is not None else "")
              + (f" | v_sat {float(V_SAT):.3f}" if args.v_clip > 0 else "")
              + (f" | flat_env {mean(stats['flat_share']):.3f} pi_flat {float(PI_FLAT_SHARE):.3f}"
                 if terrain_stats else "")
              + (f" | pushes {int(env.push_count)}" if env.push_enabled else "")
              + (f" | tracker {extra[-4]:.3f} velocity {extra[-3]:.3f} falls/step {extra[-2]:.4f} align {extra[-1]:.4f}"
                 if args.velocity else "")
              + (f" | skipped wm {int(WM_SKIP)} v {int(V_SKIP)}" if args.wm_guard > 0 or args.v_guard > 0 else ""), flush=True)  # fmt: skip
        if post_training:
            post.log(it + 1)
        if args.acp_forward_starts:
            print("G10 forward starts", json.dumps(acp.start_sampler.log()), flush=True)
        WM_SKIP.zero_(), V_SKIP.zero_()
        stats = {k: [] for k in stats}
        agg = {k: [] for k in agg}
    wall = time.time() - t_start
    out_of_time = args.max_hours is not None and wall >= args.max_hours * 3600
    timed = args.ckpt_minutes > 0 and wall >= next_ckpt_s
    if timed:
        next_ckpt_s += args.ckpt_minutes * 60
    final_ck = it + 1 == args.iterations or out_of_time
    if not final_ck and ((it + 1) % args.ckpt_every == 0 or timed or it + 1 in CKPT_AT):
        sd = pi_avg.module.state_dict() if pi_avg is not None else pi_l.state_dict()
        small = {"pi": {k: v.detach().to("cpu", copy=True) for k, v in sd.items()}, "iteration": it + 1,
                 "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
                 "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        if dagger_mode:
            dagger.export_policies(small)
        if future_motion is not None:
            small["acp_future"] = {k: v.detach().to("cpu", copy=True) for k, v in future_motion.state_dict().items()}
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        if post_training:
            small.update(post.checkpoint())
            # Keep transferable WM/critic states for selecting a validated intermediate policy.
            for key, module in (("wm", wm), ("critic", critic)):
                small[key] = {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}
            if stage3:
                small["goal_critic"] = {k: v.detach().to("cpu", copy=True) for k, v in post.goal_critic.state_dict().items()}
            if post.aligned:
                variants.export_checkpoint(small, post.mixed)
        ckpt_wait()
        CKPT_PENDING.append(CKPT_POOL.submit(_save_atomic, small, path))
    elif (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations or timed or out_of_time:
        ck = {"wm": wm.state_dict(), "pi": pi_avg.module.state_dict() if pi_avg is not None else pi_l.state_dict(), "pi_live": pi_l.state_dict(), "critic": critic.state_dict(),
              "opt_wm": opt_wm.state_dict(),
              "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(), "iteration": it + 1,
              "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
              "pi_avg": pi_avg.state_dict() if pi_avg is not None else None,
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        ck["ctrl"] = {"decay_at": DECAY_AT[0],
                      "env_bins": {"bin_G": env.bin_G.cpu(), "bin_fail": env.bin_fail.cpu(), "bin_w_avg": env.bin_w_avg.cpu()}}  # fmt: skip
        if args.acp:
            ck["ctrl"]["acp_phase"] = acp.progress.cpu()
            if future_motion is not None:
                ck["acp_future"] = future_motion.state_dict()
            if args.acp_episode_csi:
                ck["ctrl"]["acp_lane_phase"] = acp.phase.cpu()
        if ALLOC is not None:
            ck["ctrl"]["alloc"] = ALLOC.state_dict()
        if post_training:
            ck.update(post.checkpoint(full=True))
            if post.aligned:
                variants.export_checkpoint(ck, post.mixed)
        if dagger_mode:
            dagger.export_policies(ck)
        last = os.path.join(args.log_dir, "last.pt")
        torch.save(ck, last + ".tmp")
        os.replace(last + ".tmp", last)
        small = {k: ck[k] for k in ("pi", "pi_live", "wm", "iteration", "wall_time", "sim_steps", "args", "saved_at")}
        if dagger_mode:
            small.pop("pi_live")
            small["acp_teacher"] = ck["acp_teacher"]
        if future_motion is not None:
            small["acp_future"] = ck["acp_future"]
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        if post_training:
            for key in ("planner", "acp_state", "critic", "goal_critic", "acp_reference", "acp_branch_critic"):
                if key in ck:
                    small[key] = ck[key]
        torch.save(small, path + ".tmp")
        os.replace(path + ".tmp", path)
    if out_of_time:
        print(f"time budget of {args.max_hours} h reached at it {it + 1}", flush=True)
        break
ckpt_wait(drain=True)  # every background checkpoint written (a failed write raises here: non-zero exit)
CKPT_POOL.shutdown()
