"""The post-training command line is opt-in. Stage 1 keeps its exact argument dump."""
import argparse


def add_options(parser):
    parser.add_argument("--acp_h_study", choices=tuple(f"H{i}" for i in range(1,8)), default=argparse.SUPPRESS)
    for key, kind in (("unlock",int), ("model_batch",int), ("model_horizon",int),
                      ("ratio",float), ("progress",float)):
        parser.add_argument("--acp_h_" + key, type=kind, default=argparse.SUPPRESS)
    parser.add_argument("--acp_stage", type=int, choices=(2, 3))
    parser.add_argument("--acp_stage3_early_parent", type=int, default=argparse.SUPPRESS,
                        help="Warm-start Stage 3 from this exact Stage 2 iteration before reward handover completes")
    parser.add_argument("--acp_stage2_variant", choices=("freeze_decoder", "mixed", "teacher", "l_body"),
                        default=argparse.SUPPRESS, help="Stage 2 L ablations A, B, C and D respectively")
    parser.add_argument("--acp_planner_supervision", choices=("hindsight", "reference", "stage1_rollout", "flat_reference"),
                        default=argparse.SUPPRESS,
                        help="Stage 2 planner labels: reference (default), online hindsight fixed Stage 1 rollout contacts, or flat reference + terrain hindsight")
    parser.add_argument("--acp_flat_reference_reward", action="store_true", default=argparse.SUPPRESS,
                        help="Stage 2 only: keep reference contact rewards on flat clips during planner handover")
    parser.add_argument("--acp_goal_progress_weight", type=float, default=argparse.SUPPRESS,
                        help="Stage 2 XY only: reward progress toward the current goal and penalize falling behind")
    parser.add_argument("--acp_forward_view", action="store_true", default=argparse.SUPPRESS,
                        help="Give the planner an extra 80 cm of forward context in Stage 2 and 3")
    parser.add_argument("--acp_flat_teacher_weight", type=float, default=argparse.SUPPRESS,
                        help="Stage 2 flat replay: imitate the frozen Stage 1 contact actor on the same state")
    parser.add_argument("--acp_obs_start", type=int, default=1000)
    parser.add_argument("--acp_rew_start", type=int, default=2500)
    parser.add_argument("--acp_anneal", type=int, default=5000)
    parser.add_argument("--acp_goal_warmup", type=int, default=500)
    parser.add_argument("--acp_replay_episodes", type=int, default=160)
    parser.add_argument("--acp_tile_episodes", type=int, default=12)
    parser.add_argument("--acp_updates_per_24", type=int, default=10)
    parser.add_argument("--acp_planner_batch", type=int, default=4096)
    parser.add_argument("--acp_planner_chunks", type=int, default=8)
    parser.add_argument("--acp_cmd_weight", type=float, default=0.,
                        help="Optional PM actor loss on mean body-frame joystick tracking in flat worlds")


def validate_stage3_handover(ck, early_iteration=None):
    """Default to full handover. A deliberate early initialization still needs a trained planner."""
    state = ck.get("acp_state", {})
    obs, rew = state.get("eta_obs", -1.), state.get("eta_rew", -1.)
    updates = state.get("updates", 0)
    if early_iteration is None:
        if obs != 1. or rew != 1. or updates <= 0:
            raise ValueError("Stage 3 requires completed Stage 2 contact handover and a trained planner")
    elif (ck["args"].get("acp_stage") != 2 or ck.get("iteration") != early_iteration
          or not (0. < obs <= 1. and 0. <= rew <= 1.) or updates <= 0):
        raise ValueError("Early Stage 3 initialization requires the pinned Stage 2 iteration and a trained planner")
    return state


def validate(parser, args):
    if hasattr(args, "acp_stage3_early_parent") and not (
            args.acp_stage == 3 and args.acp_stage3_early_parent > 0
            and getattr(args, "acp_command", None) == "goal_xy"):
        parser.error("--acp_stage3_early_parent requires Stage 3 Goal XY and a positive Stage 2 iteration")
    if getattr(args, "acp_forward_view", False) and getattr(args, "acp_command", None) != "goal_xy":
        parser.error("--acp_forward_view requires a Goal XY planner")
    if hasattr(args, "acp_flat_teacher_weight") and not (
            args.acp_stage == 2 and getattr(args, "acp_command", None) == "goal_xy"
            and getattr(args, "acp_stage2_variant", None) == "l_body"
            and 0 < args.acp_flat_teacher_weight < float("inf")):
        parser.error("--acp_flat_teacher_weight requires a positive finite weight and Stage 2 XY l_body")
    if hasattr(args, "acp_goal_progress_weight") and not (
            args.acp_stage == 2 and getattr(args, "acp_command", None) == "goal_xy"
            and 0 < args.acp_goal_progress_weight < float("inf")):
        parser.error("--acp_goal_progress_weight requires a finite positive weight and Stage 2 Goal XY")
    if getattr(args, "acp_flat_reference_reward", False) and args.acp_stage != 2:
        parser.error("--acp_flat_reference_reward is only available in Stage 2")
    if hasattr(args, "acp_planner_supervision") and args.acp_stage != 2:
        parser.error("--acp_planner_supervision is only available in Stage 2")
    if args.acp_stage == 2 and not hasattr(args, "acp_planner_supervision"):
        args.acp_planner_supervision = "reference"
    from .h_study import validate as validate_h
    validate_h(parser, args)
    variant = getattr(args, "acp_stage2_variant", None)
    if variant and (args.acp_stage != 2 or args.pi_chunks < 1 or args.pi_batch % (4 * args.pi_chunks)
                    or args.start_alloc != "none" or args.acp_latent_weight != .1):
        parser.error("Stage 2 variants require groups of four, uniform replay and the L alignment scale .1")
    if not (args.acp and args.acp_v5 and args.acp_paper_reward and args.init and
            args.hist == 10 and args.goal_frames == 10 and args.num_envs % 16 == 0 and
            args.act_lag == "0,2" and args.pi_chunks > 0 and args.pi_batch % (2*args.pi_chunks) == 0 and
            args.enc_hidden == args.dec_hidden == "2048,1024,512,256" and args.acp_goal_warmup >= 0):
        parser.error("Use configs/dlc/t3_acp_stage2.sh or t3_acp_stage3.sh with a complete --init")
    if any((args.acp_episode_csi, args.acp_dual_encoder, args.acp_hybrid_reward, args.acp_surface_support,
            args.acp_svm_goal, args.acp_v5_ref_contacts, args.resume, args.pi_ema, args.contact_reward)):
        parser.error("Post-training takes a contact-only warm start and disables Stage 1 schedules")
    if not (0 <= args.acp_cmd_weight < float("inf") and
            0 <= args.acp_obs_start < args.acp_rew_start and args.acp_anneal > 0 and
            min(args.acp_planner_batch, args.acp_planner_chunks, args.acp_updates_per_24,
                args.acp_replay_episodes, args.acp_tile_episodes) > 0 and
            args.acp_planner_batch % args.acp_planner_chunks == 0):
        parser.error("Invalid ACP handover or planner optimization settings")
