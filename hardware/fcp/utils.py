import os
import cv2
import glob
from typing import Any, Dict, List, Union
import warnings
import pathlib
import pickle
from PIL import Image
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.patches import Circle, Rectangle, Polygon
import matplotlib.patheffects as pe
from scipy import ndimage
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import Optional, Tuple, Sequence
from matplotlib.transforms import Affine2D


class DataBuffer:
    def __init__(self, labels: List[str] = {}):
        # TODO: handle static (time-invariant) data
        self.data: Dict[Any] = {}
        for label in labels:
            self.data[label] = []
        self.labels: List[str] = labels

    def append(self, datadict):
        for label in self.labels:
            if label not in datadict:
                warnings.warn(f'no data received for label={label}', UserWarning)

        for key, val in datadict.items():
            self.data[key].append(val)

    def save(self, path: Union[str, pathlib.Path]):
        with open(path, 'wb') as f:
            pickle.dump(self.data, f)

    @classmethod
    def load(cls, path: Union[str, pathlib.Path]) -> 'DataBuffer':
        """Reconstruct a DataBuffer from a pickle written by ``save``.

        The on-disk format is the raw ``{label: [values, ...]}`` dict; the
        labels (and their order) are recovered from the dict keys, so a buffer
        loaded this way iterates identically to the one that produced it. This
        is what lets visualization run as a separate, offline stage from a
        stored run log.
        """
        with open(path, 'rb') as f:
            data = pickle.load(f)
        buffer = cls(labels=list(data.keys()))
        buffer.data = data
        return buffer

    def __iter__(self):
        lists = [self.data[label] for label in self.labels]

        for idx, values in enumerate(zip(*lists)):
            yield idx, dict(zip(self.labels, values))


def visualize(buffer: DataBuffer, dirpath: Union[str, pathlib.Path],
              camera: Optional[dict] = None, robot_rad: float = 0.4):
    """
    Generate comprehensive per-frame visualizations and summary plots.

    Per-frame dashboard (2x3 panels):
      [0,0] Occupancy Map   [0,1] Detection & Tracking (BEV)  [0,2] RGB + Plan
      [1,0] LiDAR Scan      [1,1] Velocity Commands           [1,2] Computation Time

    Args:
      camera: optional front-camera model (intrinsics + mounting) used to
              project the open-loop MPC plan onto the RGB frame.  See
              ``DEFAULT_CAMERA`` for the accepted keys; missing keys fall back
              to the Jackal/RealSense defaults.
      robot_rad: robot radius [m], sets the footprint disc size.

    Outputs under *dirpath*:
      frames/             per-frame dashboard PNGs
      rgb/                per-frame raw RGB camera PNGs (when available)
      overlay/            per-frame full-res RGB + open-loop overlay (when available)
      visualization.mp4   dashboard video
      rgb_video.mp4       RGB-only video (when available)
      overlay_video.mp4   RGB + open-loop overlay video (when available)
      timing_profile.png  computation time breakdown + pie chart
      trajectory_summary.png  trajectory, position, velocity summaries
    """
    os.makedirs(dirpath, exist_ok=True)
    frames_dir = os.path.join(dirpath, 'frames')
    rgb_dir = os.path.join(dirpath, 'rgb')
    overlay_dir = os.path.join(dirpath, 'overlay')
    os.makedirs(frames_dir, exist_ok=True)

    robot_img = Image.open(
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets/robot.png"))

    trajectory_x, trajectory_y, trajectory_th = [], [], []
    vel_lin_history, vel_ang_history = [], []
    timing_history = []
    solver_iter_history, solver_cost_history = [], []
    sdf_margin_history = []
    goal = None
    has_rgb = False
    # sqp_info can be present-but-None on every frame (teleop collection
    # logs); only use the SQP dashboard layout when some frame has SQP data.
    has_sqp = ('sqp_info' in buffer.labels
               and any(v is not None for v in buffer.data.get('sqp_info', [])))

    for idx, scene in buffer:
        x, y, th = scene['pos_x'], scene['pos_y'], scene['orient_z']
        trajectory_x.append(x)
        trajectory_y.append(y)
        trajectory_th.append(th)
        vel_lin_history.append(scene.get('cmd_linear_x', 0.0))
        vel_ang_history.append(scene.get('cmd_angular_z', 0.0))
        timing = scene.get('timing')
        if timing is not None:
            timing_history.append(timing)
        goal = scene.get('goal', goal)

        # SQP solver history
        sqp = scene.get('sqp_info')
        if sqp is not None:
            solver_iter_history.append(sqp.get('solver_iters', 0))
            solver_cost_history.append(sqp.get('solver_cost'))

        # ── save raw RGB frame + full-res open-loop overlay ──
        rgb = scene.get('rgb_image')
        if rgb is not None:
            if not has_rgb:
                os.makedirs(rgb_dir, exist_ok=True)
                os.makedirs(overlay_dir, exist_ok=True)
                has_rgb = True
            cv2.imwrite(os.path.join(rgb_dir, '{:03d}.png'.format(idx)), rgb)
            _render_rgb_overlay_frame(
                scene, camera, robot_rad,
                os.path.join(overlay_dir, '{:03d}.png'.format(idx)))

        # ── per-frame dashboard ──
        if has_sqp:
            # Expanded 3x3 layout with SQP-specific panels
            fig, axes = plt.subplots(3, 3, figsize=(26, 20))
            fig.suptitle(f'Frame {idx}  (SQP-MPC)', fontsize=16,
                         fontweight='bold')

            _draw_tsdf(axes[0, 0], scene, trajectory_x, trajectory_y,
                       x, y, th, robot_img)
            _draw_mpc_plan(axes[0, 1], scene, trajectory_x, trajectory_y,
                           x, y, th, robot_img)
            _draw_rgb(axes[0, 2], scene, camera=camera, robot_rad=robot_rad)
            _draw_occupancy_map(axes[1, 0], scene, trajectory_x, trajectory_y,
                                x, y, th, robot_img)
            _draw_scene_bev(axes[1, 1], scene, trajectory_x, trajectory_y,
                            x, y, th, robot_img)
            _draw_lidar(axes[1, 2], scene, x, y, th)
            _draw_solver_stats(axes[2, 0], solver_iter_history,
                               solver_cost_history)
            _draw_velocity_history(axes[2, 1], vel_lin_history, vel_ang_history)
            _draw_timing(axes[2, 2], timing_history)
        else:
            # Original 2x3 layout
            fig, axes = plt.subplots(2, 3, figsize=(24, 14))
            fig.suptitle(f'Frame {idx}', fontsize=16, fontweight='bold')

            _draw_occupancy_map(axes[0, 0], scene, trajectory_x, trajectory_y,
                                x, y, th, robot_img)
            _draw_scene_bev(axes[0, 1], scene, trajectory_x, trajectory_y,
                            x, y, th, robot_img)
            _draw_rgb(axes[0, 2], scene, camera=camera, robot_rad=robot_rad)
            _draw_lidar(axes[1, 0], scene, x, y, th)
            _draw_velocity_history(axes[1, 1], vel_lin_history, vel_ang_history)
            _draw_timing(axes[1, 2], timing_history)

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        filepath = os.path.join(frames_dir, '{:03d}.png'.format(idx))
        fig.savefig(filepath, dpi=120)
        plt.close(fig)
        print(f'saved frame {idx} at {filepath}')

    # ── videos ──
    _generate_video(frames_dir, os.path.join(dirpath, 'visualization.mp4'))
    if has_rgb:
        _generate_video(rgb_dir, os.path.join(dirpath, 'rgb_video.mp4'))
        _generate_video(overlay_dir, os.path.join(dirpath, 'overlay_video.mp4'))

    # ── summary plots ──
    if timing_history:
        _draw_timing_summary(timing_history, dirpath)
    if trajectory_x:
        _draw_trajectory_summary(
            trajectory_x, trajectory_y, trajectory_th,
            vel_lin_history, vel_ang_history, goal,
            dirpath, robot_img)


# ═══════════════════════════════════════════════════════════════════════
#  SQP-MPC specific panels
# ═══════════════════════════════════════════════════════════════════════

def _draw_tsdf(ax, scene, traj_x, traj_y, x, y, th, robot_img):
    """TSDF heatmap with safety contour, planned path, and linearisation."""
    ax.set_title('TSDF (Signed Distance Field)', fontsize=12,
                 fontweight='bold')

    sqp = scene.get('sqp_info') or {}   # key can hold None (teleop logs)
    tsdf = sqp.get('tsdf')
    if tsdf is None:
        ax.text(0.5, 0.5, 'No TSDF data', ha='center', va='center',
                transform=ax.transAxes, fontsize=14, color='gray')
        ax.set_xticks([]); ax.set_yticks([])
        return

    grid = tsdf['grid']
    origin = tsdf['origin']
    res = tsdf['resolution']
    n = tsdf['n_cells']
    trunc = tsdf['truncation']
    extent = [origin[0], origin[0] + n * res,
              origin[1], origin[1] + n * res]

    # Diverging colourmap: red (inside obstacle) → white (boundary) → blue (safe)
    im = ax.imshow(grid.T, origin='lower', extent=extent,
                   cmap='RdBu', vmin=-trunc, vmax=trunc, alpha=0.85,
                   zorder=1)
    plt.colorbar(im, ax=ax, label='Signed distance (m)', shrink=0.7)

    # Safety contour: SDF = r_robot + margin
    r_safe_static = sqp.get('r_static', 0.45)
    xi = np.linspace(extent[0], extent[1], n)
    yi = np.linspace(extent[2], extent[3], n)
    ax.contour(xi, yi, grid.T, levels=[r_safe_static], colors='black',
               linewidths=1.5, linestyles='--', zorder=5)
    ax.contour(xi, yi, grid.T, levels=[0.0], colors='red',
               linewidths=1.0, linestyles='-', zorder=5)

    # Linearisation half-planes
    sdf_lin = sqp.get('sdf_linearisation')
    ref_path = sqp.get('reference_path')
    if sdf_lin is not None and ref_path is not None:
        for k in range(0, len(sdf_lin), max(1, len(sdf_lin) // 4)):
            ax_k, ay_k, bk = sdf_lin[k]
            norm = np.hypot(ax_k, ay_k)
            if norm < 1e-6:
                continue
            # Draw tangent line at reference point k+1
            rp = ref_path[min(k + 1, len(ref_path) - 1)]
            perp = np.array([-ay_k, ax_k]) / norm
            t = np.linspace(-2.0, 2.0, 2)
            line = rp[np.newaxis, :] + t[:, np.newaxis] * perp
            ax.plot(line[:, 0], line[:, 1], '-', color='#ff6600',
                    linewidth=1.5, alpha=0.7, zorder=8)
        ax.plot(ref_path[:, 0], ref_path[:, 1], 'o-', color='#ff6600',
                markersize=2, linewidth=1, alpha=0.5, zorder=7,
                label='ref. traj.')

    # Planned path
    info = scene.get('info', {})
    fp = info.get('final_path')
    if fp is not None:
        ax.plot(fp[:, 0], fp[:, 1], color='#e5e557', linewidth=3,
                zorder=10, label='planned path')

    draw_robot(ax, x, y, th, robot_img)

    view_r = 6.0
    ax.set_xlim(x - view_r, x + view_r)
    ax.set_ylim(y - view_r, y + view_r)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=9)
    ax.set_ylabel('Y (m)', fontsize=9)
    ax.legend(fontsize=7, loc='upper right')


def _draw_mpc_plan(ax, scene, traj_x, traj_y, x, y, th, robot_img):
    """MPC plan with TSDF contours, dynamic exclusion zones, and trajectory."""
    ax.set_title('MPC Plan (BEV)', fontsize=12, fontweight='bold')

    sqp = scene.get('sqp_info') or {}   # key can hold None (teleop logs)
    tsdf = sqp.get('tsdf')

    # Faint TSDF contours as background context
    if tsdf is not None:
        grid = tsdf['grid']
        origin = tsdf['origin']
        res = tsdf['resolution']
        n = tsdf['n_cells']
        xi = np.linspace(origin[0], origin[0] + n * res, n)
        yi = np.linspace(origin[1], origin[1] + n * res, n)
        r_s = sqp.get('r_static', 0.45)
        ax.contourf(xi, yi, grid.T, levels=[-100, 0], colors=['#ffcccc'],
                    alpha=0.3, zorder=1)
        ax.contour(xi, yi, grid.T, levels=[0, r_s],
                   colors=['red', 'black'], linewidths=[0.8, 1.2],
                   linestyles=['-', '--'], alpha=0.5, zorder=2)

    # Dynamic obstacle exclusion zones
    dyn_obs = sqp.get('dynamic_obstacles')  # (nd, N, 2)
    r_dyn = sqp.get('r_dynamic', 0.95)
    FAR = 500.0
    if dyn_obs is not None:
        drawn_label = False
        for j in range(dyn_obs.shape[0]):
            traj_j = dyn_obs[j]
            if np.any(np.abs(traj_j) > FAR):
                continue  # sentinel slot
            kw = dict(color='#d8938d', alpha=0.5, linewidth=2, zorder=60)
            if not drawn_label:
                kw['label'] = 'pred. agents'
                drawn_label = True
            ax.plot(traj_j[:, 0], traj_j[:, 1], '--', **kw)
            # Exclusion circle at first and last step
            for step in [0, -1]:
                circ = Circle(traj_j[step], r_dyn, fc='#d8938d', ec='red',
                              alpha=0.12, linewidth=0.8, zorder=50)
                ax.add_patch(circ)

    # Robot trajectory so far
    if traj_x:
        ax.plot(traj_x, traj_y, '-', color='cyan', linewidth=1.5,
                alpha=0.7, zorder=3, label='robot traj.')

    # Planned path with velocity arrows
    info = scene.get('info', {})
    fp = info.get('final_path')
    if fp is not None:
        ax.plot(fp[:, 0], fp[:, 1], color='#e5e557', linewidth=4,
                zorder=80, label='planned path')
        # Direction arrows every 3 steps
        for k in range(0, len(fp) - 1, 3):
            dx = fp[k + 1, 0] - fp[k, 0]
            dy = fp[k + 1, 1] - fp[k, 1]
            if np.hypot(dx, dy) > 0.01:
                ax.annotate('', xy=(fp[k + 1, 0], fp[k + 1, 1]),
                            xytext=(fp[k, 0], fp[k, 1]),
                            arrowprops=dict(arrowstyle='->', color='#e5e557',
                                            lw=2), zorder=85)
    elif not info.get('feasible', True):
        ax.text(0.5, 0.02, 'INFEASIBLE', ha='center', va='bottom',
                transform=ax.transAxes, fontsize=14, color='red',
                fontweight='bold', bbox=dict(fc='white', alpha=0.8))

    draw_robot(ax, x, y, th, robot_img)

    if scene.get('goal') is not None:   # teleop collection logs have no goal
        gx, gy = scene['goal']
        ax.scatter([gx], [gy], color='#b4ff32', marker='*', s=150,
                   linewidth=2, zorder=100, edgecolors='black', label='goal')

    _overlay_plan(ax, scene, show_path=True, show_frontiers=True,
                  show_reference=True, show_status=True)

    view_r = 8.0
    ax.set_xlim(x - view_r, x + view_r)
    ax.set_ylim(y - view_r, y + view_r)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=9)
    ax.set_ylabel('Y (m)', fontsize=9)
    ax.legend(fontsize=7, loc='upper right')


def _draw_solver_stats(ax, iter_history, cost_history):
    """Dual-axis plot of IPOPT iterations and solver cost over frames."""
    ax.set_title('Solver Diagnostics', fontsize=12, fontweight='bold')

    if not iter_history:
        ax.text(0.5, 0.5, 'No solver data', ha='center', va='center',
                transform=ax.transAxes, fontsize=14, color='gray')
        return

    frames = np.arange(len(iter_history))

    # IPOPT iterations (left axis)
    color_iter = '#2196F3'
    ax.bar(frames, iter_history, color=color_iter, alpha=0.6, width=0.8,
           label='IPOPT iters', zorder=5)
    ax.set_xlabel('Frame', fontsize=9)
    ax.set_ylabel('IPOPT Iterations', fontsize=9, color=color_iter)
    ax.tick_params(axis='y', labelcolor=color_iter)
    ax.set_ylim(bottom=0)

    # Cost (right axis)
    valid_costs = [c for c in cost_history if c is not None]
    if valid_costs:
        ax2 = ax.twinx()
        color_cost = '#E91E63'
        cost_vals = [c if c is not None else np.nan for c in cost_history]
        ax2.plot(frames, cost_vals, '-o', color=color_cost, markersize=2,
                 linewidth=1.5, label='cost', zorder=10)
        ax2.set_ylabel('Cost', fontsize=9, color=color_cost)
        ax2.tick_params(axis='y', labelcolor=color_cost)

        # Merged legend
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8,
                  loc='upper right')
    else:
        ax.legend(fontsize=8, loc='upper right')


# ═══════════════════════════════════════════════════════════════════════
#  Per-frame panel helpers
# ═══════════════════════════════════════════════════════════════════════

def _overlay_plan(ax, scene, show_path=True, show_frontiers=True,
                  show_reference=False, show_status=False):
    """Overlay frontier-planner output on a BEV axis.

    Draws the candidate frontiers, the selected target frontier, the global
    A* path, and -- optionally -- the per-stage reference handed to the MPC.
    No-op for runs whose data predates the planner (no ``'plan'`` field), so it
    is safe on legacy ``data.pkl`` files.
    """
    plan = scene.get('plan')
    if not plan:
        return

    if show_frontiers:
        fr = plan.get('frontiers')
        if fr is not None and len(fr) > 0:
            fr = np.asarray(fr)
            ax.scatter(fr[:, 0], fr[:, 1], s=22, marker='o', facecolors='none',
                       edgecolors='#ff9800', linewidths=1.2, alpha=0.9,
                       zorder=70, label='frontiers')
        tgt = plan.get('frontier')
        if tgt is not None:
            tgt = np.asarray(tgt).reshape(2)
            ax.scatter([tgt[0]], [tgt[1]], s=120, marker='D', color='#ff1493',
                       edgecolors='black', linewidths=1.0, zorder=78,
                       label='target frontier')

    if show_path:
        path = plan.get('path')
        if path is not None and len(path) > 1:
            path = np.asarray(path)
            ax.plot(path[:, 0], path[:, 1], '-', color='#ff1493', linewidth=2.0,
                    alpha=0.9, zorder=72, label='global path')

    if show_reference:
        ref = plan.get('reference')
        if ref is not None and len(ref) > 0:
            ref = np.asarray(ref)
            ax.plot(ref[:, 0], ref[:, 1], ':', color='#1e90ff', linewidth=2.0,
                    marker='o', markersize=3, alpha=0.95, zorder=74,
                    label='MPC reference')

    if show_status:
        status = plan.get('status', '')
        if status:
            txt = f'plan: {status}' + ('  [replan]' if plan.get('replan') else '')
            ax.text(0.02, 0.98, txt, transform=ax.transAxes, fontsize=8,
                    va='top', ha='left', color='#ad1457', fontweight='bold',
                    bbox=dict(fc='white', alpha=0.7, pad=1.5), zorder=120)


def _draw_occupancy_map(ax, scene, traj_x, traj_y, x, y, th, robot_img):
    """Render the local occupancy grid with robot pose, trajectory, and goal."""
    ax.set_title('Occupancy Map', fontsize=12, fontweight='bold')

    occ = scene.get('occupancy_map')
    if occ is None:
        ax.text(0.5, 0.5, 'No occupancy data', ha='center', va='center',
                transform=ax.transAxes, fontsize=14, color='gray')
        ax.set_xticks([])
        ax.set_yticks([])
        return

    prob = occ['prob']
    origin = occ['origin']
    res = occ['resolution']
    n = prob.shape[0]
    extent = [origin[0], origin[0] + n * res,
              origin[1], origin[1] + n * res]

    # White = free (0), grey = unknown (0.5), black = occupied (1)
    ax.imshow(prob.T, origin='lower', extent=extent, cmap='Greys',
              vmin=0, vmax=1, alpha=0.85, zorder=1)

    if traj_x:
        ax.plot(traj_x, traj_y, '-', color='#e5e557', linewidth=2,
                label='trajectory', zorder=5)

    draw_robot(ax, x, y, th, robot_img)

    if scene.get('goal') is not None:   # teleop collection logs have no goal
        gx, gy = scene['goal']
        ax.scatter([gx], [gy], color='#b4ff32', marker='*', s=150,
                   label='goal', linewidth=2, zorder=10, edgecolors='black')

    _overlay_plan(ax, scene, show_path=True, show_frontiers=True,
                  show_reference=False, show_status=True)

    view_r = 8.0
    ax.set_xlim(x - view_r, x + view_r)
    ax.set_ylim(y - view_r, y + view_r)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=9)
    ax.set_ylabel('Y (m)', fontsize=9)
    ax.legend(fontsize=8, loc='upper right')


def _draw_scene_bev(ax, scene, traj_x, traj_y, x, y, th, robot_img,
                    track_discs=True, goal_marker=True):
    """BEV scene with detections, tracking, predictions, and planned path.

    ``track_discs=False`` skips the filled r=0.4 m disc under each tracked
    dynamic object (the id label stays); ``goal_marker=False`` leaves the
    goal to the caller (the panel renderers draw a map pin instead of the
    star).  Defaults keep the dashboard bit-identical."""
    ax.set_title('Detection & Tracking (BEV)', fontsize=12, fontweight='bold')

    # ── detection points ──
    detect = scene.get('detect')
    if detect is not None:
        pts = detect.get_points()
        if pts is not None and len(pts) > 0:
            ax.scatter(pts[:, 0], pts[:, 1], s=0.5, color='tab:gray',
                       alpha=0.4, zorder=5, label='lidar pts')

    # ── dynamic tracked objects ──
    track = scene.get('track', {})
    trajs = track.get('trajectories', {})
    otypes = track.get('object_types', {})
    dynamic = {oid: t for oid, t in trajs.items()
               if otypes.get(oid) == 'dynamic'}
    track_labeled = False
    for oid, traj in dynamic.items():
        traj_np = np.array(traj)
        kw = dict(color='#97a6cc', linewidth=1, zorder=50)
        if not track_labeled:
            kw['label'] = 'tracked obj.'
            track_labeled = True
        ax.plot(traj_np[:, 0], traj_np[:, 1], **kw)
        center = traj_np[-1]
        if track_discs:
            circ = Circle(center, 0.4, fc='#97a6cc', ec='black', alpha=0.9,
                          zorder=90)
            ax.add_patch(circ)
            ax.text(center[0], center[1], str(oid), ha='center', va='center',
                    fontsize=7, zorder=100)
        else:
            ax.text(center[0], center[1], str(oid), ha='center', va='center',
                    fontsize=7, zorder=100, fontweight='bold',
                    bbox=dict(fc='white', ec='none', alpha=0.7, pad=1))

    # ── predictions ──
    pred = scene.get('predict', {})
    pred_labeled = False
    for oid, p in pred.items():
        if p is not None:
            kw = dict(color='#d8938d', alpha=0.6, zorder=80, linewidth=3)
            if not pred_labeled:
                kw['label'] = 'prediction'
                pred_labeled = True
            ax.plot(p[:, 0], p[:, 1], **kw)

    # ── controller planned path + feasible set ──
    info = scene.get('info', {})
    if info.get('feasible'):
        safe_paths = info.get('safe_paths')
        if safe_paths is not None:
            for sp in safe_paths[:20]:
                ax.plot(sp[:, 0], sp[:, 1], color='#9dcda8', alpha=0.15,
                        linewidth=1, zorder=70)
        fp = info.get('final_path')
        if fp is not None:
            ax.plot(fp[:, 0], fp[:, 1], color='#e5e557', linewidth=4,
                    zorder=80, label='planned path')
    else:
        ax.text(0.5, 0.02, 'INFEASIBLE', ha='center', va='bottom',
                transform=ax.transAxes, fontsize=14, color='red',
                fontweight='bold', bbox=dict(fc='white', alpha=0.8))

    # ── robot trajectory so far ──
    if traj_x:
        ax.plot(traj_x, traj_y, '-', color='cyan', linewidth=1.5,
                alpha=0.7, zorder=3, label='robot traj.')

    draw_robot(ax, x, y, th, robot_img)

    if goal_marker and scene.get('goal') is not None:   # teleop logs: no goal
        gx, gy = scene['goal']
        ax.scatter([gx], [gy], color='#b4ff32', marker='*', s=150,
                   linewidth=2, zorder=100, edgecolors='black', label='goal')

    view_r = 10.0
    ax.set_xlim(x - view_r, x + view_r)
    ax.set_ylim(y - view_r, y + view_r)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=9)
    ax.set_ylabel('Y (m)', fontsize=9)
    ax.legend(fontsize=8, loc='upper right')


# ═══════════════════════════════════════════════════════════════════════
#  Front-camera RGB panel + open-loop trajectory overlay
# ═══════════════════════════════════════════════════════════════════════

# Default front-camera model: RealSense on a Clearpath Jackal.  Intrinsics from
# /camera/color/camera_info; extrinsics from the tf static chain in
# fcp/transformations.txt (camera_color_optical_frame -> os_sensor for the
# lever-arm, gx5_link -> wheels for the ground plane).  ``load_camera_config``
# reads fcp/config/camera.yaml and overrides these; they are the in-code
# fallback if the file is missing.  The pose frame is os_sensor (the lidar), so
# the forward/lateral offsets are the camera's position relative to it.
DEFAULT_CAMERA = {
    'fx': 603.812, 'fy': 604.004, 'cx': 315.875, 'cy': 235.697,
    'width': 640, 'height': 480,
    'cam_height': 0.284,      # optical-centre height above the floor [m]
    'vertical_offset': -0.1598,  # camera above os_sensor [m] (it is below)
    'forward_offset': 0.0902, # camera ahead of os_sensor (pose frame) [m]
    'lateral_offset': 0.0325, # camera left of os_sensor [m]
    'pitch': 0.0789,          # downward optical tilt [rad] (4.52 deg, bag fit)
    'roll': 0.0,              # roll about the optical axis [rad] -- level mount
}

# Camera config shipped with the repo (intrinsics + ground extrinsics).
DEFAULT_CAMERA_CONFIG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'config', 'camera.yaml')

# Fixed colour of the open-loop plan overlay (teal); only its opacity varies
# along the planning horizon.  
OPEN_LOOP_COLOR = (0.16, 0.92, 0.78)


def load_camera_config(path=None):
    """Load the front-camera model into a flat dict for ``visualize(camera=...)``.

    Merges the ``intrinsics`` and ``extrinsics`` sections of the YAML over
    ``DEFAULT_CAMERA``.  Falls back to ``DEFAULT_CAMERA`` (with a warning) if the
    file is missing or unreadable, so callers never need to special-case it.
    """
    import yaml
    path = path or DEFAULT_CAMERA_CONFIG
    cam = dict(DEFAULT_CAMERA)
    try:
        with open(path) as f:
            cfg = yaml.safe_load(f) or {}
        for section in ('intrinsics', 'extrinsics'):
            cam.update({k: v for k, v in (cfg.get(section) or {}).items()})
    except FileNotFoundError:
        warnings.warn(f'camera config not found at {path}; using DEFAULT_CAMERA')
    except Exception as e:                                   # noqa: BLE001
        warnings.warn(f'failed to read camera config {path}: {e}; '
                      'using DEFAULT_CAMERA')
    return cam


def detection_camera_model(path=None):
    """Camera model for detection backprojection: ``(intrinsics, extrinsics)``.

    Single source of truth for every hardware runner that feeds
    ``CameraDetector`` (``run_fcp_mpc``, ``run_sqp_mpc``,
    ``tools/collect_hw_cp_cache``): reads ``fcp/config/camera.yaml`` via
    :func:`load_camera_config` and returns

      intrinsics : {'fx', 'fy', 'cx', 'cy'}
      extrinsics : {'R': (3, 3), 't': (3, 1)}  -- camera(optical) -> robot,
                   i.e. ``p_robot = R @ [X_c right, Y_c down, Z_c fwd] + t``

    ``R`` maps the optical axes onto the robot frame (x fwd / y left / z up),
    composed with the mount pitch/roll from the yaml as the transpose of
    ``GroundCameraProjector``'s robot->optical rotation, so detection
    backprojection and the RGB plan overlay can never disagree on the camera
    pose.  With a level mount (pitch = roll = 0) this is exactly the fixed
    axis map ``[[0,0,1],[-1,0,0],[0,-1,0]]``; since 2026-11-08 the yaml
    carries the measured 4.52 deg downward pitch.  ``t`` is
    the camera lever-arm from the pose frame (os_sensor) -- the same offsets
    the lidar path implicitly uses, so camera and lidar detections stay
    mutually consistent under either pose source.  All three components are
    in the **os_sensor frame**, the frame of the raw lidar points the
    ``FrustumLocalizer`` projects into the image: ``t_z`` is
    ``vertical_offset`` (the camera sits 0.16 m *below* the lidar), not the
    height above the ground.  Until 2026-10-05 ``t_z`` was ``cam_height``
    (+0.302 m), which projected every lidar point 0.46 m too low in the image
    (the development notes (not included)).  ``ground_z`` is the height
    of that frame's origin above the ground, for consumers that want
    above-ground heights (``CameraDetector._byproducts``).

    Calibration collection and deployment MUST both use this helper: a CP
    cache calibrated under one camera geometry and deployed under another
    breaks the exchangeability the coverage guarantee rests on.
    """
    c = load_camera_config(path)
    intrinsics = {k: float(c[k]) for k in ('fx', 'fy', 'cx', 'cy')}

    cp, sp = np.cos(float(c.get('pitch', 0.0))), np.sin(float(c.get('pitch', 0.0)))
    cr, sr = np.cos(float(c.get('roll', 0.0))), np.sin(float(c.get('roll', 0.0)))
    # robot -> optical, composed exactly as in GroundCameraProjector:
    # Rz(roll) @ Rx(pitch) @ R0
    R0 = np.array([[0., -1., 0.],
                   [0., 0., -1.],
                   [1., 0., 0.]])
    Rx = np.array([[1., 0., 0.],
                   [0., cp, -sp],
                   [0., sp, cp]])
    Rz = np.array([[cr, -sr, 0.],
                   [sr, cr, 0.],
                   [0., 0., 1.]])
    extrinsics = {
        'R': (Rz @ Rx @ R0).T,
        't': np.array([[float(c.get('forward_offset', 0.0902))],
                       [float(c.get('lateral_offset', 0.0325))],
                       [float(c.get('vertical_offset', -0.1598))]]),
        'ground_z': (float(c.get('cam_height', 0.284))
                     - float(c.get('vertical_offset', -0.1598))),
    }
    return intrinsics, extrinsics


class GroundCameraProjector:
    """Pinhole projector for world ground-plane points (z = 0) onto the image.

    Frame conventions match ``CameraDetector``: the robot frame is
    x-forward / y-left / z-up and the optical frame is x-right / y-down /
    z-forward (OpenCV).  A point lies *in front of* the camera iff its optical
    depth ``z`` is positive.
    """

    def __init__(self, robot_x, robot_y, robot_th, cam=None):
        c = dict(DEFAULT_CAMERA)
        if cam:
            c.update({k: v for k, v in cam.items() if v is not None})
        self.fx, self.fy = float(c['fx']), float(c['fy'])
        self.cx, self.cy = float(c['cx']), float(c['cy'])
        self.W, self.H = int(c['width']), int(c['height'])
        self.h = float(c['cam_height'])
        self.x_off = float(c['forward_offset'])
        self.y_off = float(c.get('lateral_offset', 0.0))
        self.rx, self.ry, self.rth = robot_x, robot_y, robot_th

        cp, sp = np.cos(float(c['pitch'])), np.sin(float(c['pitch']))
        cr, sr = np.cos(float(c.get('roll', 0.0))), np.sin(float(c.get('roll', 0.0)))
        # robot -> optical (level): right = -left, down = -up, fwd = forward
        R0 = np.array([[0., -1., 0.],
                       [0.,  0., -1.],
                       [1.,  0., 0.]])
        # downward pitch about the optical x (right) axis
        Rx = np.array([[1., 0., 0.],
                       [0., cp, -sp],
                       [0., sp,  cp]])
        # roll about the optical z (viewing) axis
        Rz = np.array([[cr, -sr, 0.],
                       [sr,  cr, 0.],
                       [0.,  0., 1.]])
        self.R = Rz @ Rx @ R0

    def project(self, pts_xy, eps=1e-3):
        """world ground pts (M,2) -> (uv (M,2), front mask (M,), depth (M,))."""
        pts = np.asarray(pts_xy, float).reshape(-1, 2)
        c, s = np.cos(self.rth), np.sin(self.rth)
        dx, dy = pts[:, 0] - self.rx, pts[:, 1] - self.ry
        fwd = dx * c + dy * s
        left = -dx * s + dy * c
        # position relative to the camera mount, expressed in robot axes
        rel = np.stack([fwd - self.x_off, left - self.y_off,
                        np.full(fwd.shape, -self.h)], axis=1)
        cam = rel @ self.R.T                       # -> optical frame (M,3)
        Z = cam[:, 2]
        front = Z > eps
        Zc = np.where(front, Z, 1.0)               # avoid div-by-zero behind cam
        u = self.fx * cam[:, 0] / Zc + self.cx
        v = self.fy * cam[:, 1] / Zc + self.cy
        return np.stack([u, v], axis=1), front, Z


def _overlay_detection_boxes(ax, scene, color='#00ff88'):
    """Draw camera / fused detection bounding boxes on the image axis."""
    detect = scene.get('detect')
    if detect is None:
        return
    for det in detect:
        if getattr(det, 'image_bbox', None) is None:
            continue
        x1, y1, x2, y2 = det.image_bbox
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1, edgecolor=color,
                         facecolor='none', lw=1.8, zorder=20)
        rect.set_path_effects([pe.withStroke(linewidth=3.2,
                                             foreground=(0, 0, 0, 0.45))])
        ax.add_patch(rect)
        parts = []
        if det.label:
            parts.append(det.label)
        if det.confidence < 1.0:
            parts.append(f'{det.confidence:.2f}')
        if parts:
            ax.text(x1, y1 - 4, ' '.join(parts), fontsize=7, color=color,
                    bbox=dict(fc='black', alpha=0.5, pad=1), va='bottom',
                    zorder=21)


def _add_horizon_legend(ax, base_rgb, near_alpha, far_alpha):
    """Inset legend: a fixed-colour bar whose opacity fades near -> horizon."""
    # Dark backing panel so the legend stays legible over the overlay/photo.
    ax.add_patch(Rectangle((0.02, 0.018), 0.36, 0.10, transform=ax.transAxes,
                           facecolor=(0, 0, 0, 0.55), edgecolor=(1, 1, 1, 0.45),
                           linewidth=0.8, zorder=44))
    cax = ax.inset_axes([0.04, 0.055, 0.30, 0.025])
    cax.patch.set_alpha(0.0)                       # show the dark panel through
    strip = np.empty((1, 256, 4))
    strip[..., 0], strip[..., 1], strip[..., 2] = base_rgb
    strip[0, :, 3] = np.linspace(near_alpha, far_alpha, 256)
    cax.imshow(strip, aspect='auto', extent=[0, 1, 0, 1])
    cax.set_yticks([])
    cax.set_xticks([0, 1])
    cax.set_xticklabels(['now', 'horizon'])
    cax.tick_params(labelsize=7, colors='white', length=0, pad=1)
    for lbl in cax.get_xticklabels():
        lbl.set_path_effects([pe.withStroke(linewidth=2, foreground='black')])
    for sp in cax.spines.values():
        sp.set_edgecolor('white')
        sp.set_linewidth(0.8)
    ttl = cax.set_title('open-loop horizon', fontsize=8, color='white', pad=3)
    ttl.set_path_effects([pe.withStroke(linewidth=2, foreground='black')])


def _draw_plan_ribbon(ax, proj, path_xy, robot_rad, base_rgb,
                      near_alpha=0.62, far_alpha=0.07, n_resample=160):
    """Draw the open-loop plan as a robot-width ground ribbon.

    The path half-width is ``robot_rad`` on the ground (so the band narrows
    with distance under perspective).  A single fixed colour is used and only
    the opacity fades along the horizon (``near_alpha`` -> ``far_alpha``).
    Rendered as a rasterised vertical alpha mask clipped to the ribbon outline,
    which is smooth and free of boundary lines / seams.  See
    Returns True iff anything was drawn.
    """
    path = np.asarray(path_xy, float).reshape(-1, 2)
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    if seg[-1] < 1e-6:
        return False
    # resample to a dense, smooth polyline so the alpha gradient is smooth
    ss = np.linspace(0.0, seg[-1], n_resample)
    path = np.column_stack([np.interp(ss, seg, path[:, 0]),
                            np.interp(ss, seg, path[:, 1])])

    tang = np.gradient(path, axis=0)
    tang /= np.maximum(np.hypot(tang[:, 0], tang[:, 1]), 1e-9)[:, None]
    perp = np.column_stack([-tang[:, 1], tang[:, 0]])

    M = len(path)
    Luv, Lf, _ = proj.project(path + robot_rad * perp)
    Ruv, Rf, _ = proj.project(path - robot_rad * perp)
    Cuv, Cf, _ = proj.project(path)

    front = Lf & Rf & Cf
    if front.sum() < 2:
        return False
    idx = np.where(front)[0]

    # Ribbon outline as one closed polygon (left edge forward, right edge back)
    # -> no internal seams.
    outline = np.vstack([Luv[idx], Ruv[idx][::-1]])

    # Fixed-colour image with a vertical opacity gradient; each centre row is
    # tied to its horizon fraction so alpha fades near (bright) -> far (faint).
    H_img, W_img = proj.H, proj.W
    rows = Cuv[idx, 1]
    fracs = idx / (M - 1)
    a_of_frac = near_alpha + (far_alpha - near_alpha) * fracs
    order = np.argsort(rows)
    alpha_col = np.interp(np.arange(H_img), rows[order], a_of_frac[order],
                          left=a_of_frac[order][0], right=a_of_frac[order][-1])
    img = np.empty((H_img, W_img, 4))
    img[..., 0], img[..., 1], img[..., 2] = base_rgb
    img[..., 3] = alpha_col[:, None]
    im = ax.imshow(img, extent=[-0.5, W_img - 0.5, H_img - 0.5, -0.5],
                   zorder=8, interpolation='bilinear')
    im.set_clip_path(Polygon(outline, closed=True, transform=ax.transData))
    return True


def _draw_open_loop_overlay(ax, scene, camera=None, robot_rad=0.4,
                            base_color=OPEN_LOOP_COLOR,
                            near_alpha=0.62, far_alpha=0.07,
                            show_legend=True):
    """Overlay the open-loop MPC plan as a robot-width ground ribbon.

    The planned (x, y) horizon (``info['final_path']``) is projected onto the
    world ground plane and rendered as a single thick line whose width equals
    the robot's width (2*robot_rad), drawn in one fixed colour whose intensity
    fades along the planning horizon.  Operates in image-pixel coordinates, so
    call it *after* ``ax.imshow`` of the RGB frame.
    """
    rgb = scene.get('rgb_image')
    info = scene.get('info', {})
    fp = info.get('final_path')
    if rgb is None:
        return
    H, W = rgb.shape[:2]

    cam = dict(DEFAULT_CAMERA)
    if camera:
        cam.update({k: v for k, v in camera.items() if v is not None})
    cam['width'], cam['height'] = W, H        # honour the actual frame size

    # Patches/images must not rescale the image framing.
    xlim0, ylim0 = ax.get_xlim(), ax.get_ylim()

    if fp is None or len(fp) < 2:
        if not info.get('feasible', True):
            ax.text(0.5, 0.5, 'NO FEASIBLE PLAN', transform=ax.transAxes,
                    ha='center', va='center', fontsize=15, color='#ff5252',
                    fontweight='bold',
                    bbox=dict(fc='black', alpha=0.45, pad=4), zorder=60)
        return

    fp = np.asarray(fp, float)[:, :2]
    proj = GroundCameraProjector(scene['pos_x'], scene['pos_y'],
                                 scene['orient_z'], cam)

    if _draw_plan_ribbon(ax, proj, fp, robot_rad, base_color,
                         near_alpha=near_alpha, far_alpha=far_alpha) \
            and show_legend:
        _add_horizon_legend(ax, base_color, near_alpha, far_alpha)

    ax.set_xlim(xlim0)
    ax.set_ylim(ylim0)


def _render_rgb_overlay_frame(scene, camera, robot_rad, out_path):
    """Render a full-resolution front-view frame with the open-loop overlay."""
    rgb = scene.get('rgb_image')
    if rgb is None:
        return False
    H, W = rgb.shape[:2]
    dpi = 100
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), zorder=0)
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.axis('off')
    _overlay_detection_boxes(ax, scene)
    _draw_open_loop_overlay(ax, scene, camera=camera, robot_rad=robot_rad)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return True


def _draw_rgb(ax, scene, camera=None, robot_rad=0.4):
    """Front-view RGB frame with detections and the open-loop plan overlay."""
    ax.set_title('Front Camera + Open-Loop Plan', fontsize=12,
                 fontweight='bold')
    rgb = scene.get('rgb_image')
    if rgb is not None:
        ax.imshow(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), zorder=0)
        _overlay_detection_boxes(ax, scene)
        _draw_open_loop_overlay(ax, scene, camera=camera, robot_rad=robot_rad)
    else:
        ax.text(0.5, 0.5, 'Camera not available', ha='center', va='center',
                transform=ax.transAxes, fontsize=14, color='gray')
        ax.set_facecolor('#f0f0f0')
    ax.set_xticks([])
    ax.set_yticks([])


def _draw_lidar(ax, scene, robot_x, robot_y, robot_th):
    """BEV scatter of raw LiDAR world-frame points, coloured by distance."""
    ax.set_title('LiDAR Scan (BEV)', fontsize=12, fontweight='bold')
    pts = scene.get('lidar_points')
    if pts is not None and len(pts) > 0:
        dists = np.sqrt((pts[:, 0] - robot_x) ** 2 +
                        (pts[:, 1] - robot_y) ** 2)
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=dists, cmap='viridis',
                        s=0.5, alpha=0.7, zorder=5)
        plt.colorbar(sc, ax=ax, label='Distance (m)', shrink=0.7)
    else:
        ax.text(0.5, 0.5, 'No LiDAR data', ha='center', va='center',
                transform=ax.transAxes, fontsize=14, color='gray')

    # Robot marker with heading arrow
    ax.plot(robot_x, robot_y, 'r^', markersize=10, zorder=100)
    dx = 0.6 * np.cos(robot_th)
    dy = 0.6 * np.sin(robot_th)
    ax.annotate('', xy=(robot_x + dx, robot_y + dy),
                xytext=(robot_x, robot_y),
                arrowprops=dict(arrowstyle='->', color='red', lw=2),
                zorder=100)

    view_r = 8.0
    ax.set_xlim(robot_x - view_r, robot_x + view_r)
    ax.set_ylim(robot_y - view_r, robot_y + view_r)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=9)
    ax.set_ylabel('Y (m)', fontsize=9)


def _draw_velocity_history(ax, vel_lin, vel_ang):
    """Dual-axis line plot of linear and angular velocity command history."""
    ax.set_title('Velocity Commands', fontsize=12, fontweight='bold')
    frames = np.arange(len(vel_lin))

    ln1 = ax.plot(frames, vel_lin, color='tab:blue', linewidth=1.5,
                  label='linear (m/s)')
    ax.fill_between(frames, vel_lin, alpha=0.15, color='tab:blue')
    ax2 = ax.twinx()
    ln2 = ax2.plot(frames, vel_ang, color='tab:orange', linewidth=1.5,
                   label='angular (rad/s)')
    ax2.fill_between(frames, vel_ang, alpha=0.15, color='tab:orange')

    ax.set_xlabel('Frame', fontsize=9)
    ax.set_ylabel('Linear vel. (m/s)', fontsize=9, color='tab:blue')
    ax2.set_ylabel('Angular vel. (rad/s)', fontsize=9, color='tab:orange')
    ax.tick_params(axis='y', labelcolor='tab:blue')
    ax2.tick_params(axis='y', labelcolor='tab:orange')

    lns = ln1 + ln2
    labs = [l.get_label() for l in lns]
    ax.legend(lns, labs, fontsize=8, loc='upper left')


def _draw_timing(ax, timing_history):
    """Stacked area chart of per-frame computation time breakdown."""
    ax.set_title('Computation Time', fontsize=12, fontweight='bold')
    if not timing_history:
        ax.text(0.5, 0.5, 'No timing data', ha='center', va='center',
                transform=ax.transAxes, fontsize=14, color='gray')
        return

    frames = np.arange(len(timing_history))
    map_t = [t['map'] for t in timing_history]
    det_t = [t['detect_track'] for t in timing_history]
    pred_t = [t['predict'] for t in timing_history]
    plan_t = [t['plan'] for t in timing_history]

    ax.stackplot(frames, map_t, det_t, pred_t, plan_t,
                 labels=['Map', 'Detect+Track', 'Predict', 'Plan'],
                 colors=['#2196F3', '#FF9800', '#4CAF50', '#E91E63'],
                 alpha=0.8)
    ax.set_xlabel('Frame', fontsize=9)
    ax.set_ylabel('Time (s)', fontsize=9)
    ax.legend(fontsize=8, loc='upper right')


# ═══════════════════════════════════════════════════════════════════════
#  Summary / post-run outputs
# ═══════════════════════════════════════════════════════════════════════

def _generate_video(frames_dir, output_path, fps=5):
    """Assemble sequential PNGs into an MP4 video."""
    frame_files = sorted(glob.glob(os.path.join(frames_dir, '*.png')))
    if not frame_files:
        return
    try:
        sample = cv2.imread(frame_files[0])
        h, w = sample.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        for f in frame_files:
            writer.write(cv2.imread(f))
        writer.release()
        print(f'saved video at {output_path}')
    except Exception as e:
        warnings.warn(f'Video generation failed: {e}')


def _draw_timing_summary(timing_history, dirpath):
    """Stacked area + pie chart of computation-time statistics."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    frames = np.arange(len(timing_history))
    map_t = np.array([t['map'] for t in timing_history])
    det_t = np.array([t['detect_track'] for t in timing_history])
    pred_t = np.array([t['predict'] for t in timing_history])
    plan_t = np.array([t['plan'] for t in timing_history])
    total_t = np.array([t['total'] for t in timing_history])

    ax1.stackplot(frames, map_t, det_t, pred_t, plan_t,
                  labels=['Map', 'Detect+Track', 'Predict', 'Plan'],
                  colors=['#2196F3', '#FF9800', '#4CAF50', '#E91E63'],
                  alpha=0.8)
    ax1.plot(frames, total_t, 'k--', linewidth=1.5,
             label='Total (incl. overhead)')
    ax1.set_xlabel('Frame')
    ax1.set_ylabel('Time (s)')
    ax1.set_title('Computation Time per Frame')
    ax1.legend(fontsize=9)

    avgs = {
        'Map': float(np.mean(map_t)),
        'Detect+Track': float(np.mean(det_t)),
        'Predict': float(np.mean(pred_t)),
        'Plan': float(np.mean(plan_t)),
    }
    ax2.pie(avgs.values(), labels=avgs.keys(), autopct='%1.1f%%',
            colors=['#2196F3', '#FF9800', '#4CAF50', '#E91E63'],
            textprops={'fontsize': 10})
    ax2.set_title(
        f'Average Breakdown ({np.mean(total_t) * 1000:.1f} ms / frame)',
        fontsize=11)

    fig.tight_layout()
    path = os.path.join(dirpath, 'timing_profile.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'saved timing profile at {path}')


def _draw_trajectory_summary(traj_x, traj_y, traj_th,
                              vel_lin, vel_ang, goal,
                              dirpath, robot_img):
    """Three-panel summary: BEV trajectory, position vs frame, velocity vs frame."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # (a) BEV trajectory with heading arrows
    ax = axes[0]
    ax.plot(traj_x, traj_y, '-', color='tab:blue', linewidth=2,
            label='trajectory')
    n = max(1, len(traj_x) // 15)
    for i in range(0, len(traj_x), n):
        ddx = 0.3 * np.cos(traj_th[i])
        ddy = 0.3 * np.sin(traj_th[i])
        ax.annotate('', xy=(traj_x[i] + ddx, traj_y[i] + ddy),
                    xytext=(traj_x[i], traj_y[i]),
                    arrowprops=dict(arrowstyle='->', color='tab:blue', lw=1.5))
    ax.scatter([traj_x[0]], [traj_y[0]], color='green', marker='o', s=120,
               label='start', zorder=100, edgecolors='black')
    ax.scatter([traj_x[-1]], [traj_y[-1]], color='red', marker='s', s=120,
               label='end', zorder=100, edgecolors='black')
    if goal is not None:
        ax.scatter([goal[0]], [goal[1]], color='#b4ff32', marker='*', s=200,
                   label='goal', zorder=100, edgecolors='black')
    ax.set_aspect('equal')
    ax.set_title('Robot Trajectory', fontsize=12, fontweight='bold')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (b) Position vs frame
    ax = axes[1]
    frames = np.arange(len(traj_x))
    ax.plot(frames, traj_x, label='X', linewidth=1.5)
    ax.plot(frames, traj_y, label='Y', linewidth=1.5)
    ax.set_xlabel('Frame')
    ax.set_ylabel('Position (m)')
    ax.set_title('Position vs. Frame', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # (c) Velocity commands vs frame
    ax = axes[2]
    ax.plot(frames, vel_lin, label='linear (m/s)', color='tab:blue',
            linewidth=1.5)
    ax.plot(frames, vel_ang, label='angular (rad/s)', color='tab:orange',
            linewidth=1.5)
    ax.set_xlabel('Frame')
    ax.set_ylabel('Velocity')
    ax.set_title('Velocity Commands', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(dirpath, 'trajectory_summary.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'saved trajectory summary at {path}')


# ═══════════════════════════════════════════════════════════════════════
#  Shared helpers
# ═══════════════════════════════════════════════════════════════════════

def draw_robot(ax, position_x, position_y, orientation_z, robot_img):
    img_rotated = OffsetImage(Image.fromarray(ndimage.rotate(
        robot_img, np.rad2deg(orientation_z))), zoom=0.05, zorder=3)
    ax.add_artist(AnnotationBbox(
        img_rotated, (position_x, position_y), frameon=False))


def build_grid(ego_box: float, H: int, W: int):
    xs = np.linspace(-ego_box/2, ego_box/2, W)
    ys = np.linspace(-ego_box/2, ego_box/2, H)
    Xg, Yg = np.meshgrid(xs, ys)
    return xs, ys, Xg, Yg

# ============================================================
#  Reflection utility
# ============================================================

def reflect_to_box(pos: np.ndarray, box: float) -> np.ndarray:
    """Reflects a 2D point back into [0, box]^2 domain (reflective BC)."""
    pos = np.asarray(pos, dtype=float).copy()
    for i in range(2):
        if pos[i] < 0:
            pos[i] = -pos[i]
        if pos[i] > box:
            pos[i] = 2 * box - pos[i]
        while pos[i] < 0 or pos[i] > box:
            if pos[i] < 0:
                pos[i] = -pos[i]
            if pos[i] > box:
                pos[i] = 2 * box - pos[i]
    return pos

def reflect_vectorized(pts: np.ndarray, box: float) -> np.ndarray:

    pts = np.abs(pts)
    
    mask_upper = pts > box
    if np.any(mask_upper):
        pts[mask_upper] = 2.0 * box - pts[mask_upper]
        
    return pts

# ============================================================
# Distance field computation
# ============================================================

def distance_field_single_obstacle(point: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray) -> np.ndarray:
    """Compute Euclidean distance field to a single obstacle point."""
    px, py = point
    return np.sqrt((grid_x - px) ** 2 + (grid_y - py) ** 2).astype(np.float32)

# ---------------------------
# Global matplotlib defaults
# ---------------------------

def set_mpl_defaults(fontsize: int = 12, tight_layout: bool = True) -> None:
    plt.rcParams.update({
        "font.size": fontsize,
        "axes.titlesize": fontsize,
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize - 1,
        "ytick.labelsize": fontsize - 1,
    })
    if tight_layout:
        plt.rcParams["figure.autolayout"] = True


# ---------------------------
# Small plotting helpers
# ---------------------------

def _set_box_axes(ax: plt.Axes, box: float) -> None:
    ax.set_xlim(0, box)
    ax.set_ylim(0, box)
    ax.set_aspect("equal")

def plot_distance_field(
    ax: plt.Axes,
    field: np.ndarray,           # (H, W)
    box: float,
    robot_traj: Optional[np.ndarray] = None,  # (T, 2)
    obst_traj: Optional[np.ndarray] = None,   # (T, 2)
    t: Optional[int] = None,                  # time index for highlighting
    title: Optional[str] = None
) -> None:
    im = ax.imshow(field, extent=[0, box, 0, box], origin="lower")
    if robot_traj is not None:
        Tuse = (t + 1) if (t is not None) else robot_traj.shape[0]
        ax.plot(robot_traj[:Tuse, 0], robot_traj[:Tuse, 1], "b-", lw=1)
        if t is not None:
            ax.plot(robot_traj[t, 0], robot_traj[t, 1], "bo", ms=5)
    if obst_traj is not None:
        Tuse = (t + 1) if (t is not None) else obst_traj.shape[0]
        ax.plot(obst_traj[:Tuse, 0], obst_traj[:Tuse, 1], "r-", lw=1)
        if t is not None:
            ax.plot(obst_traj[t, 0], obst_traj[t, 1], "rx", ms=7, mew=2)
    if title:
        ax.set_title(title)
    _set_box_axes(ax, box)


def distance_field_points(points_rel: np.ndarray, Xg_rel: np.ndarray, Yg_rel: np.ndarray) -> np.ndarray:
    """Min Euclidean distance to one or multiple points, in EGO frame."""
    if points_rel.ndim == 1:  # (2,)
        px, py = points_rel
        d2 = (Xg_rel - px) ** 2 + (Yg_rel - py) ** 2
        return np.sqrt(d2).astype(np.float32)
    # (M,2): accumulate the min over *squared* distances and take a single
    # sqrt at the end. sqrt is monotonic, so min_k sqrt(d2_k) == sqrt(min_k d2_k)
    # bit-for-bit, while doing one grid-wide sqrt instead of one per point.
    d2min = None
    for p in points_rel:
        px, py = p
        d2 = (Xg_rel - px) ** 2 + (Yg_rel - py) ** 2
        d2min = d2 if d2min is None else np.minimum(d2min, d2)
    return np.sqrt(d2min).astype(np.float32)

def plot_unsafe_mask(
    ax: plt.Axes,
    field: np.ndarray,         # (H, W)
    box: float,
    safe_threshold: float,
    title: Optional[str] = None
) -> None:
    mask = (field < safe_threshold).astype(float)
    cmap = plt.cm.colors.ListedColormap(['white', 'red'])
    ax.imshow(mask, extent=[0, box, 0, box], origin="lower", cmap=cmap, vmin=0, vmax=1)
    if title:
        ax.set_title(title)
    _set_box_axes(ax, box)

def plot_forecast_vs_true(
    ax: plt.Axes,
    lower_field: np.ndarray,   # (H, W) predicted lower-bound field
    true_field: np.ndarray,    # (H, W)
    box: float,
    safe_threshold: float,
    title: Optional[str] = None
) -> None:
    # forecasted unsafe if lower_bound < threshold
    mask_forecast = (lower_field < safe_threshold).astype(float)
    mask_true = (true_field < safe_threshold).astype(float)

    ax.imshow(mask_forecast, extent=[0, box, 0, box], origin="lower",
              cmap="Reds", alpha=0.5, vmin=0, vmax=1)
    ax.imshow(mask_true, extent=[0, box, 0, box], origin="lower",
              cmap="Blues", alpha=0.5, vmin=0, vmax=1)
    if title:
        ax.set_title(title)
    _set_box_axes(ax, box)


def world_to_ego(points: np.ndarray, agent_xy: np.ndarray, align_heading=False, heading_rad=0.0):
    """Translate (and optionally rotate) world coords to ego coords centered at agent_xy.
    points: (...,2); agent_xy: (2,)
    returns (...,2)
    """
    rel = points - agent_xy[None, ...] if points.ndim == 2 else points - agent_xy
    if align_heading:
        c, s = np.cos(-heading_rad), np.sin(-heading_rad)
        R = np.array([[c, -s],[s, c]], dtype=np.float32)
        if rel.ndim == 2:
            rel = rel @ R.T
        else:
            rel = rel @ R.T
    return rel



# ---------------------------
# Animation helper
# ---------------------------

def animate_cp_comparison(
    agent_traj: np.ndarray,            # (T,2) robot in WORLD
    obst_traj:  np.ndarray,            # (T,2) obstacle in WORLD
    true_fields_ego: np.ndarray,       # (T,hH,hW) TRUE distance field on EGO grid at time t
    lower_fields_ego: np.ndarray,      # (T,hH,hW) CP lower-bound field on EGO grid at time t
    box: float,                        # WORLD domain [0,box]^2 (for axes limits)
    ego_box: float,                    # EGO window size [-L/2,L/2]^2 placed at robot pose
    safe_threshold: float,
    h: int,
    headings: np.ndarray = None,       # (T,) yaw [rad]; if None, no rotation
    interval: int = 150
):
    """
    Visualize ego-centric TRUE/CP rasters by painting them into the WORLD axes.
    Frame = t (decision time), we compare/display at tph = t + h.
    """
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    axs = np.array(axs)

    T = min(agent_traj.shape[0], obst_traj.shape[0],
            true_fields_ego.shape[0], lower_fields_ego.shape[0])
    if T <= h + 1:
        raise ValueError(f"Not enough time steps for horizon h={h}. Got T={T}.")

    world_extent = [0, box, 0, box]
    cmap_warn = plt.cm.colors.ListedColormap(['white', 'red'])

    def draw_ego_raster(ax, raster_ego, x, y, heading_rad=0.0, alpha=1.0,
                        cmap=None, vmin=None, vmax=None):
        L = float(ego_box)
        ego_extent = [-L/2, L/2, -L/2, L/2]  # ego coords
        im = ax.imshow(raster_ego, extent=ego_extent, origin="lower",
                       cmap=cmap, alpha=alpha, vmin=vmin, vmax=vmax)
        trans = Affine2D().rotate(heading_rad).translate(x, y) + ax.transData
        im.set_transform(trans)
        im.set_clip_on(True)
        return im

    def update(t):
        if t < 1 or t >= T - h:
            return
        for ax in axs.flat:
            ax.cla()

        tph = t + h
        x, y = agent_traj[tph]
        yaw = float(headings[tph]) if headings is not None else 0.0

        # ---------- (1,1) TRUE distance field (EGO) placed in WORLD ----------
        F_true_ego = true_fields_ego[tph]
        draw_ego_raster(axs[0, 0], F_true_ego, x, y, heading_rad=yaw, alpha=1.0)
        axs[0, 0].plot(agent_traj[:tph+1, 0], agent_traj[:tph+1, 1], 'b-', lw=1)
        axs[0, 0].plot(obst_traj[:tph+1, 0],  obst_traj[:tph+1, 1],  'r-', lw=1)
        axs[0, 0].plot(agent_traj[tph, 0], agent_traj[tph, 1], 'bo', ms=5)
        axs[0, 0].plot(obst_traj[tph, 0],  obst_traj[tph, 1],  'rx', ms=7, mew=2)
        axs[0, 0].set_title(f"TRUE distance (ego → world) at t+h (t={t} → {tph})")
        axs[0, 0].set_xlim([0, box])
        axs[0, 0].set_ylim([0, box])
        axs[0, 0].set_aspect('equal')

        # ---------- (1,2) CP lower field (EGO) placed in WORLD ----------
        lower_ego = lower_fields_ego[tph]
        draw_ego_raster(axs[0, 1], lower_ego, x, y, heading_rad=yaw, alpha=1.0)
        axs[0, 1].plot(agent_traj[:tph+1, 0], agent_traj[:tph+1, 1], 'b-', lw=1)
        axs[0, 1].plot(obst_traj[:tph+1, 0],  obst_traj[:tph+1, 1],  'r-', lw=1)
        axs[0, 1].plot(agent_traj[tph, 0], agent_traj[tph, 1], 'bo', ms=5)
        axs[0, 1].plot(obst_traj[tph, 0],  obst_traj[tph, 1],  'rx', ms=7, mew=2)
        axs[0, 1].set_title(f"CP lower (ego → world) at t+h (t={t} → {tph})")
        axs[0, 1].set_xlim([0, box])
        axs[0, 1].set_ylim([0, box])
        axs[0, 1].set_aspect('equal')

        # ---------- (2,1) TRUE unsafe mask (EGO) placed in WORLD ----------
        mask_true = (F_true_ego < safe_threshold).astype(float)
        draw_ego_raster(axs[1, 0], mask_true, x, y, heading_rad=yaw,
                        alpha=1.0, cmap=cmap_warn, vmin=0, vmax=1)
        axs[1, 0].plot(agent_traj[:tph+1, 0], agent_traj[:tph+1, 1], 'b-', lw=1)
        axs[1, 0].plot(obst_traj[:tph+1, 0],  obst_traj[:tph+1, 1],  'r-', lw=1)
        axs[1, 0].plot(agent_traj[tph, 0], agent_traj[tph, 1], 'bo', ms=5)
        axs[1, 0].plot(obst_traj[tph, 0],  obst_traj[tph, 1],  'rx', ms=7, mew=2)
        axs[1, 0].set_title("TRUE unsafe mask (ego → world)")
        axs[1, 0].set_xlim([0, box])
        axs[1, 0].set_ylim([0, box])
        axs[1, 0].set_aspect('equal')

        # ---------- (2,2) Overlay: CP unsafe (ego) vs TRUE unsafe (ego), both in WORLD ----------
        axs[1, 1].plot(agent_traj[:tph+1, 0], agent_traj[:tph+1, 1], 'b-', lw=1)
        axs[1, 1].plot(obst_traj[:tph+1, 0],  obst_traj[:tph+1, 1],  'r-', lw=1)
        axs[1, 1].plot(agent_traj[tph, 0], agent_traj[tph, 1], 'bo', ms=5)
        axs[1, 1].plot(obst_traj[tph, 0],  obst_traj[tph, 1],  'rx', ms=7, mew=2)
        # TRUE unsafe (blue)
        draw_ego_raster(axs[1, 1], mask_true, x, y, heading_rad=yaw,
                        alpha=0.5, cmap="Blues", vmin=0, vmax=1)
        # CP unsafe (red)
        mask_forecast = (lower_ego < safe_threshold).astype(float)
        draw_ego_raster(axs[1, 1], mask_forecast, x, y, heading_rad=yaw,
                        alpha=0.5, cmap="Reds", vmin=0, vmax=1)
        axs[1, 1].set_title("Unsafe: CP (red, ego→world) vs TRUE (blue, ego→world)")
        axs[1, 1].set_xlim([0, box])
        axs[1, 1].set_ylim([0, box])
        axs[1, 1].set_aspect('equal')

    ani = FuncAnimation(fig, update, frames=range(1, T - h), blit=False, interval=interval)
    return ani

def animate_cp_comparison_multi(
    agent_traj: np.ndarray,
    obst_traj:  np.ndarray,
    obst_pred_traj: np.ndarray,
    true_fields_ego: np.ndarray,
    lower_fields_ego: np.ndarray,
    box: float,
    ego_box: float,           # (unused; kept for the signature)
    safe_threshold: float,
    h: int,
    headings: np.ndarray = None,
    interval: int = 150
):
    # Ensure 3D for obstacle trajectories
    if obst_traj.ndim == 2:
        obst_traj = obst_traj[:, np.newaxis, :]
    if obst_pred_traj.ndim == 2:
        obst_pred_traj = obst_pred_traj[:, np.newaxis, :]

    T_obs, M, _ = obst_traj.shape
    T_pred, M2, _ = obst_pred_traj.shape
    assert M == M2, "M must match between true and pred traj"

    T = min(agent_traj.shape[0], T_obs, T_pred,
            true_fields_ego.shape[0], lower_fields_ego.shape[0])
    if T < 2:
        raise ValueError(f"Not enough time steps for animation. Got T={T}.")

    set_mpl_defaults(fontsize=12, tight_layout=False)

    fig, axs = plt.subplots(
        2, 2,
        figsize=(9.5, 8.0),   # (wider so that the 2x2 panels stay large)
        dpi=180,
        constrained_layout=True
    )
    fig.patch.set_facecolor("white")
    axs = np.array(axs)

    cmap_warn = plt.cm.colors.ListedColormap(['white', 'red'])
    cmap = plt.cm.get_cmap("tab10", M)
    colors = [cmap(i) for i in range(M)]

    def _setup_ax(ax: plt.Axes, title: str):
        ax.set_xlim(0, box)
        ax.set_ylim(0, box)
        ax.set_aspect("equal", adjustable="box")  # equal aspect, filling the subplot
        ax.set_title(title, fontsize=12, pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.8)

    _setup_ax(axs[0, 0], f"TRUE Dist @ target time (H={h})")
    _setup_ax(axs[0, 1], f"CP lower @ target time (H={h})")
    _setup_ax(axs[1, 0], "TRUE Unsafe (red)")
    _setup_ax(axs[1, 1], "Unsafe: CP (light) vs TRUE (dark)")

    # --- images created once ---
    world_extent = [0, box, 0, box]
    im_true = axs[0, 0].imshow(true_fields_ego[0], extent=world_extent, origin="lower",
                               interpolation="nearest", zorder=0)
    im_low  = axs[0, 1].imshow(lower_fields_ego[0], extent=world_extent, origin="lower",
                               interpolation="nearest", zorder=0)

    im_mask_true = axs[1, 0].imshow((true_fields_ego[0] < safe_threshold).astype(np.float32),
                                    extent=world_extent, origin="lower",
                                    cmap=cmap_warn, vmin=0, vmax=1,
                                    alpha=0.75, interpolation="nearest", zorder=0)

    im_overlay_true = axs[1, 1].imshow((true_fields_ego[0] < safe_threshold).astype(np.float32),
                                       extent=world_extent, origin="lower",
                                       cmap="Blues", vmin=0, vmax=1,
                                       alpha=0.40, interpolation="nearest", zorder=0)
    im_overlay_cp   = axs[1, 1].imshow((lower_fields_ego[0] < safe_threshold).astype(np.float32),
                                       extent=world_extent, origin="lower",
                                       cmap="Reds", vmin=0, vmax=1,
                                       alpha=0.50, interpolation="nearest", zorder=1)

    # --- agent lines/point per subplot ---
    agent_lines = []
    agent_pts = []
    for ax in axs.flat:
        ln, = ax.plot([], [], "b-", lw=2.2, zorder=2)
        pt, = ax.plot([], [], "bo", ms=6, zorder=3)
        agent_lines.append(ln)
        agent_pts.append(pt)

    # --- obstacle true/pred lines & markers per subplot and per obstacle ---
    obst_true_lines = [[None]*M for _ in range(4)]
    obst_pred_lines = [[None]*M for _ in range(4)]
    obst_true_pts   = [[None]*M for _ in range(4)]
    obst_pred_pts   = [[None]*M for _ in range(4)]

    for k, ax in enumerate(axs.flat):
        for m in range(M):
            col = colors[m]
            lt, = ax.plot([], [], "-",  color=col, lw=1.6, alpha=0.95, zorder=2)
            lp, = ax.plot([], [], "--", color=col, lw=1.3, alpha=0.75, zorder=2)
            pt_t, = ax.plot([], [], "x", color=col, ms=8, mew=2.2, zorder=3)
            pt_p, = ax.plot([], [], "o", color=col, ms=5, alpha=0.85, zorder=3)
            obst_true_lines[k][m] = lt
            obst_pred_lines[k][m] = lp
            obst_true_pts[k][m]   = pt_t
            obst_pred_pts[k][m]   = pt_p

    def update(t):
        t = int(t)

        # --- update images ---
        im_true.set_data(true_fields_ego[t])
        im_low.set_data(lower_fields_ego[t])

        mask_true = (true_fields_ego[t] < safe_threshold).astype(np.float32)
        mask_cp   = (lower_fields_ego[t] < safe_threshold).astype(np.float32)
        im_mask_true.set_data(mask_true)
        im_overlay_true.set_data(mask_true)
        im_overlay_cp.set_data(mask_cp)

        # --- update agent ---
        ax_x = agent_traj[:t+1, 0]
        ax_y = agent_traj[:t+1, 1]
        for k in range(4):
            agent_lines[k].set_data(ax_x, ax_y)
            agent_pts[k].set_data([agent_traj[t, 0]], [agent_traj[t, 1]])

        # --- update obstacles ---
        for k in range(4):
            for m in range(M):
                obst_true_lines[k][m].set_data(obst_traj[:t+1, m, 0], obst_traj[:t+1, m, 1])
                obst_pred_lines[k][m].set_data(obst_pred_traj[:t+1, m, 0], obst_pred_traj[:t+1, m, 1])

                obst_true_pts[k][m].set_data([obst_traj[t, m, 0]], [obst_traj[t, m, 1]])
                obst_pred_pts[k][m].set_data([obst_pred_traj[t, m, 0]], [obst_pred_traj[t, m, 1]])

        axs[0, 0].set_title(f"TRUE Dist @ target time (H={h}, t={t})", pad=8)
        axs[0, 1].set_title(f"CP lower @ target time (H={h}, t={t})", pad=8)

        # return the list of artists (not required with blit=False)
        arts = [im_true, im_low, im_mask_true, im_overlay_true, im_overlay_cp]
        arts += agent_lines + agent_pts
        for k in range(4):
            for m in range(M):
                arts += [obst_true_lines[k][m], obst_pred_lines[k][m],
                         obst_true_pts[k][m], obst_pred_pts[k][m]]
        return arts

    fig.subplots_adjust(left=0.03, right=0.97, top=0.93, bottom=0.04,
                        wspace=0.07, hspace=0.10)

    ani = FuncAnimation(fig, update, frames=range(T), blit=False, interval=interval)
    return ani


def set_mpl_latex_style():
    """
    Matplotlib style that matches LaTeX (Computer Modern).
    Intended for paper-quality figures.
    """

    plt.rcParams.update({
        # Use LaTeX for all text rendering
        "text.usetex": True,

        # Font family
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman"],

        # Font sizes (paper-friendly)
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,

        # Line aesthetics
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.1,
        "lines.markersize": 4,

        # Figure quality
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })

def render_cp_comparison_paper_multi(
    agent_traj: np.ndarray,
    obst_traj: np.ndarray,
    obst_pred_traj: np.ndarray,
    true_fields_ego: np.ndarray,
    lower_fields_ego: np.ndarray,
    box: float,
    ego_box: float,                 # signature compatibility (not used here)
    safe_threshold: float,
    h: int,
    headings: np.ndarray = None,     # signature compatibility (optional)
    interval: int = 150,             # signature compatibility (not used here)
    *,
    t: Optional[int] = None,         # frame index to render (default: middle)
    use_target_time: bool = True,    # if True: render at t+h; else at t
    show_points: bool = True,        # robot/obstacle markers
    show_safe_contour: bool = True,  # plot D(x)=r_safe contour
    cmap: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    dpi: int = 300,
    figsize: Tuple[float, float] = (6.8, 2.8),
    savepath: Optional[str] = None,
) -> Tuple[plt.Figure, Sequence[plt.Axes]]:
    """
    Paper-ready static figure (2 panels): True SDF vs CP lower SDF.

    This is a drop-in *call-style compatible* companion to
    `animate_cp_comparison_multi(...)`, but returns a static figure
    for papers instead of an animation.

    Parameters are intentionally similar to the animation function for convenience.
    """

    set_mpl_latex_style()

    # -----------------------------
    # Normalize obstacle shapes
    # -----------------------------
    if obst_traj.ndim == 2:
        obst_traj = obst_traj[:, np.newaxis, :]
    if obst_pred_traj.ndim == 2:
        obst_pred_traj = obst_pred_traj[:, np.newaxis, :]

    T = min(agent_traj.shape[0], obst_traj.shape[0], obst_pred_traj.shape[0],
            true_fields_ego.shape[0], lower_fields_ego.shape[0])

    if T <= 0:
        raise ValueError("Empty trajectories/fields (T <= 0).")

    # Choose t if not provided
    if t is None:
        t = max(0, (T // 2) - (h if use_target_time else 0))

    t = int(np.clip(t, 0, T - 1))
    tph = t + h if use_target_time else t
    if tph >= T:
        raise ValueError(f"Requested target time t+h={tph} exceeds available T={T}.")

    # Fields to render
    F_true = true_fields_ego[tph]
    F_cp   = lower_fields_ego[tph]

    # -----------------------------
    # Shared color scale
    # -----------------------------
    if vmin is None or vmax is None:
        stacked = np.stack([F_true, F_cp], axis=0)
        if vmin is None:
            vmin = float(np.nanpercentile(stacked, 1.0))
        if vmax is None:
            vmax = float(np.nanpercentile(stacked, 99.0))
        if vmax <= vmin:
            vmax = vmin + 1e-6

    # -----------------------------
    # Figure
    # -----------------------------
    fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi, constrained_layout=True)
    ax0, ax1 = axes
    extent = [0.0, float(box), 0.0, float(box)]

    im0 = ax0.imshow(F_true, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
    im1 = ax1.imshow(F_cp,   origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)

    # -----------------------------
    # Optional: safety contour D(x)=r_safe
    # -----------------------------
    if show_safe_contour and (safe_threshold is not None):
        Hh, Ww = F_true.shape
        xs = np.linspace(0.0, box, Ww)
        ys = np.linspace(0.0, box, Hh)
        X, Y = np.meshgrid(xs, ys)

        # Left: true SDF threshold
        ax0.contour(
            X, Y, F_true,
            levels=[safe_threshold],
            colors="white",
            linestyles="--",
            linewidths=1.4,
        )

        # Right: true SDF threshold (reference)
        ax1.contour(
            X, Y, F_true,
            levels=[safe_threshold],
            colors="white",
            linestyles="--",
            linewidths=1.2,
            alpha=0.8,
        )

        # Right: conformal lower-bound threshold
        ax1.contour(
            X, Y, F_cp,
            levels=[safe_threshold],
            colors="red",
            linestyles="--",
            linewidths=1.6,
        )
    # -----------------------------
    # Optional: markers (robot + obstacles)
    # -----------------------------
    if show_points:
        robot_xy = agent_traj[tph]
        obst_xy  = obst_traj[tph]  # (M,2)
        for ax in (ax0, ax1):
            ax.plot(robot_xy[0], robot_xy[1], "o", ms=3.5)
            ax.plot(obst_xy[:, 0], obst_xy[:, 1], "x", ms=4.0, mew=1.2)

    # -----------------------------
    # Formatting
    # -----------------------------
    ax0.set_title(r"\textbf{True SDF}", pad=3)
    ax1.set_title(r"\textbf{Conformal lower bound}", pad=3)

    for ax in (ax0, ax1):
        ax.set_xlim(0, box)
        ax.set_ylim(0, box)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.8)

    # One shared colorbar
    cbar = fig.colorbar(im1, ax=axes, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(labelsize=9)
    cbar.set_label(r"Distance", fontsize=8)

    if savepath is not None:
        fig.savefig(savepath, bbox_inches="tight", pad_inches=0.02)

    return fig, axes


def _stats_ms(arr):
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {"mean": np.nan, "p50": np.nan, "p90": np.nan, "p99": np.nan, "max": np.nan}
    return {
        "mean": float(np.mean(a)),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
    }