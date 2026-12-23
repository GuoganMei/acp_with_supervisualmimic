"""Replay the first fixed trial of each task and verify the trajectory against the paired report."""
import argparse
import copy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
import torch
from acp_play import Player, goal_indicator
from scripts.record_acp_tasks import font, Scene
from scripts.compare_acp_stage1_xy import native, read_report
from scripts.eval_acp_goal_xy import rollout
from partymimic.terrain import top

ROOT = Path("reports/acp_goal_xy/single_updown")
META = Path("configs/acp/stage1_dagger.json")
W, H, VW, VH = 1792, 1008, 874, 392
BG, INK, MUTED = "#0c1523", "#f5f8fe", "#bbcada"
COLORS = ["#c4b9ff", "#6aebce"]
TASKS = (("flat", 0, "平地行走"), ("box", 1, "翻越 58 cm 箱子"), ("stairs", 2, "上楼梯"),
         ("stairs_down", 2, "下楼梯"), ("sit", 3, "走近、转身、坐下"))
TITLE, LABEL, SMALL = font(31,True), font(23,True), font(20)


class Capture(Player):
    def step(self, command=None):
        ok = super().step(command)
        self.qs.append(self.data.qpos.copy())
        return ok


def prepare(meta, it, clips):
    panels = []
    for role in ('contact','reference'):
        for name in ('only','rl'):
            item=meta["groups"][name]
            file=Path("logs/acp") / item["run"] / f'ckpt_{it:06d}.pt'
            data=read_report(ROOT/'raw'/f'dagger_{name}_{role}_{it}.json.gz')
            if hashlib.sha256(file.read_bytes()).hexdigest()!=data["sha256"]:
                raise ValueError("Unexpected checkpoint")
            with contextlib.redirect_stdout(io.StringIO()):
                player=Capture(SimpleNamespace(ckpt=file,clips=clips,acp_encoder=role,clip=None,
                                               terrain="flat",start_frame=0))
            assert (player.encoder,player.iteration,player.dagger)==(role,it,name)
            panels.append((player,native(data)))
    return panels


def forward(data, task, kind):
    label=next(key for key in data[0][1] if key[0]==task)
    name=label[1]
    output=[]
    for p,cases in data:
        p.box, p.index=kind,p.clips[kind].index(name)
        with contextlib.redirect_stdout(io.StringIO()):
            p.load(0)
        p.qs=[p.data.qpos.copy()]
        actual=rollout(p,None)
        if not all(cases[label][k]==val for k,val in actual.items()):
            raise ValueError(f"Trajectory does not match the evaluation for {name} {p.dagger} {p.encoder}")
        p.qs=np.stack(p.qs)
        output.append(dict(student=p.dagger,role=p.encoder,passed=actual.get("passed",actual["stable"]),
                           joint_rmse_rad=actual['joint_rmse_rad'],root_xy_m=actual['mean_xy_m']))
    for p,_ in data:
        np.testing.assert_array_equal(p.pose,data[0][0].pose)
    return name,output


def render_copy(p):
    # Only the render model changes. Recorded generalized coordinates and the physics plant are untouched.
    v=copy.copy(p)
    m=v.model=copy.copy(p.model)
    for idx in range(m.ntex):
        w,h,ch=(int(x[idx]) for x in (m.tex_width,m.tex_height,m.tex_nchannel))
        first=m.tex_adr[idx]
        data=m.tex_data[first:first+w*h*ch]
        if m.tex_type[idx]==mj.mjtTexture.mjTEXTURE_SKYBOX:
            sky=mj.MjModel.from_xml_string(
                f'<mujoco><asset><texture type="skybox" builtin="gradient" rgb1="0.12 0.20 0.31" rgb2="0.47 0.59 0.71" '
                f'width="{w}" height="{h}" nchannel="{ch}"/></asset></mujoco>')
            data[:]=sky.tex_data
        elif m.texture(idx).name.endswith('groundplane'):
            pixels=data.reshape(-1,ch)
            bright=pixels[:,0].copy()
            pixels[bright<39,:3]=[44,62,79]
            pixels[(bright>=39)&(bright<170),:3]=[55,74,94]
            pixels[bright>=170,:3]=[83,105,127]
    m.light_castshadow[0]=False
    m.light_pos[-1]=[1,-2,7]
    m.light_dir[-1]=[.21,.26,-1.]
    m.light_dir[-1]/=np.linalg.norm(m.light_dir[-1])
    m.vis.quality.shadowsize=4096
    m.vis.map.shadowclip=1.35
    m.vis.map.fogstart=.48
    m.vis.map.fogend=2.5
    m.vis.rgba.fog[:3]=[.38,.50,.66]
    m.vis.rgba.haze[:3]=[.38,.50,.66]
    return v


class Panel(Scene):
    def __init__(self,p,task):
        p = render_copy(p)
        super().__init__(p,VW,VH)
        self.data=mj.MjData(p.model)
        self.data.mocap_pos[:]=p.data.mocap_pos
        self.data.mocap_quat[:]=p.data.mocap_quat
        self.camera.distance=2.91 if task in ("flat","sit") else 3.16
        self.camera.elevation=-14. if task=="flat" else -15.
        delta=p.pose[len(p.qs)-1,:2]-p.pose[0,:2]
        direction=delta/np.linalg.norm(delta)
        self.camera.azimuth=float(np.degrees(np.arctan2(*direction[::-1]))+(68 if task in ("box","stairs","sit") else 110))
        centers=p.qs[:,:3].copy()
        centers[:,:2]+=.19*direction
        centers[:,2]=.88*p.qs[:,2]+.09
        window=np.hanning(35);window/=window.sum()
        self.look=np.stack([np.convolve(np.pad(c,17,mode='edge'),window,'valid') for c in centers.T],1)

    def image(self,k):
        p=self.p
        self.data.qpos[:]=p.qs[k]
        mj.mj_forward(p.model,self.data)
        self.camera.lookat[:]=self.look[k]
        mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN,self.ctx)
        mj.mjv_updateScene(p.model,self.data,self.opt,None,self.camera,mj.mjtCatBit.mjCAT_ALL,self.scene)
        self.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
        mj.mjr_render(self.rect,self.scene,self.ctx)
        xy=p.motion.goal_xy_w[k]
        z=top(p.scene_box.reshape(-1,7),xy[:1],xy[1:]).item()
        goal_indicator(self.scene,self.rect,np.r_[xy.numpy(),z+.07])
        mj.mjr_readPixels(self.buf,None,self.rect,self.ctx)
        if np.ptp(self.buf)<10:
            raise ValueError("Blank frame")
        return Image.fromarray(np.flipud(self.buf).copy())


def background(ix,it,title,panels):
    base=Image.new('RGB',(W,H),BG)
    pen=ImageDraw.Draw(base)
    pen.text((20,34),f"{ix:02d}  /  05     {title}",anchor="lm",fill=INK,font=TITLE)
    pen.text((W-20,34),f"T3_27     /     ACP Stage 1     /     {it:,} 轮     /     同步回放  1×",
             anchor="rm",fill=MUTED,font=LABEL)
    labels=["仅 DAgger","DAgger + MBRL"]
    for i,view in enumerate(panels):
        x=15+(i%2)*(VW+14)
        y=91+i//2*436
        role='学生' if i<2 else '教师'
        group=(labels[i%2]+'    ·    接触计划') if i<2 else f"{48269+i%2}    ·    参考运动"
        pen.rounded_rectangle((x,y-13,x+5,y+13),radius=2,fill=COLORS[i%2])
        pen.text((x+16,y),role+"    "+group,font=LABEL,anchor='lm',fill=COLORS[i%2])
    return base


def compose(k,n,base,panels):
    frame=base.copy()
    pen=ImageDraw.Draw(frame)
    for i,view in enumerate(panels):
        x=15+(i%2)*(VW+14)
        y=91+i//2*436
        delta=np.linalg.norm(view.p.qs[k,:2]-view.p.pose[k,:2])
        pen.text((x+VW-3,y),f'根 XY 误差   {delta*100:5.1f} cm',anchor='rm',fill=INK,font=SMALL)
        frame.paste(view.image(k),(x,y+22))
    pen.text((18,969),"绿色菱形为目标 XY，画面边缘箭头指向目标",font=SMALL,anchor='lm',fill=MUTED)
    pen.text((W//2,969),"固定评测名单第 1 段     /     相机分别跟随机器人",font=SMALL,anchor='mm',fill=MUTED)
    pen.text((W-18,969),f"{k/50:05.2f}   /   {n/50:.2f} s",font=LABEL,anchor='rm',fill=INK)
    pen.rectangle((16,995,W-16,1000),fill='#253753')
    pen.rectangle((16,995,16+(W-32)*k/n,1000),fill='#62dfd1')
    return frame


@torch.inference_mode()
def main(opt):
    torch.set_num_threads(1)
    meta=read_report(META)
    panels=prepare(meta,opt.iteration,opt.clips)
    opt.output.parent.mkdir(parents=True, exist_ok=True)
    preview=opt.output.parent/opt.output.stem
    preview.mkdir(exist_ok=True)
    temp=opt.output.with_suffix(".partial.mp4")
    command=[imageio_ffmpeg.get_ffmpeg_exe(),"-nostdin","-loglevel","error","-y","-f","rawvideo",
             "-pix_fmt","rgb24","-s",f"{W}x{H}","-r","25","-i","-","-vcodec","libx264","-threads","4",
             "-preset","veryfast","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)]
    gl=mj.GLContext(VW,VH)
    gl.make_current()
    meta_out=[]
    count=0
    try:
        with subprocess.Popen(command,stdin=subprocess.PIPE) as ff:
            for ix,(task,kind,title) in enumerate(TASKS,1):
                name,outcome=forward(panels,task,kind)
                n=len(panels[0][0].qs)-1
                views=[Panel(player,task) for player,_ in panels]
                base=background(ix,opt.iteration,title,views)
                print(ix,task,name,n,[r["passed"] for r in outcome],flush=True)
                meta_out.append(dict(task=task,clip=name,first_video_frame=count,steps=n,outcome=outcome))
                try:
                    frames=list(range(2,n+1,2))
                    if frames[-1]!=n:
                        frames.append(n)
                    sample=frames[int((.8 if task=='sit' else .55)*len(frames))]
                    for k in frames:
                        frame=compose(k,n,base,views)
                        if k in (sample,frames[-1]):
                            frame.resize((1120,630),Image.Resampling.LANCZOS).save(preview/f'{ix}_{task}_{k}.jpg',quality=94)
                        ff.stdin.write(frame.tobytes())
                        count+=1
                finally:
                    for view in views:
                        view.ctx.free()
        if ff.returncode:
            raise RuntimeError(f"Encoder failed with {ff.returncode}")
    finally:
        gl.free()
    temp.replace(opt.output)
    manifest=dict(iteration=opt.iteration,frames=count,fps=25,scenes=meta_out,
                  sha256=hashlib.sha256(opt.output.read_bytes()).hexdigest())
    opt.output.with_suffix(".json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print('validated',count,opt.output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('iteration',type=int)
    parser.add_argument('clips',type=Path)
    parser.add_argument('output',type=Path)
    main(parser.parse_args())
