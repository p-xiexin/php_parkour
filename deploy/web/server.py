"""Viser scene and diagnostic sidebar for the T2."""

from html import escape
from pathlib import Path

import numpy as np
import viser

from deploy.sim.control import SIM_ENDPOINT, request
from deploy.web.scene import RobotScene


def table(columns, rows):
    header = ''.join(f'<th scope="col">{escape(title)}</th>' for title in columns)
    body = ''.join(
        '<tr>' + ''.join(f'<td>{escape(value)}</td>' for value in row) + '</tr>'
        for row in rows
    )
    return f'<table class="t2-data"><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'


def number(value, decimals=1):
    return '—' if value is None else f'{value:.{decimals}f}'


def depth_preview(frame):
    gray = np.rint(np.clip((3.0 - frame) / 2.7, 0, 1) * 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


class WebServer:
    def __init__(self, model, host, port, source):
        label = 'T2 · Simulation' if source == 'sim' else 'T2 · Hardware'
        self.server = viser.ViserServer(host=host, port=port, label=label, verbose=False)
        try:
            if port and self.server.get_port() != port:
                raise OSError(f'Web port {port} is already in use')
            self.scene = RobotScene(self.server, model, source)
            gui = self.server.gui
            gui.configure_theme(control_layout='fixed', control_width='large', show_logo=False,
                                show_share_button=False, brand_color=(33, 115, 108))
            css = Path(__file__).with_name('style.css').read_text()
            gui.add_html(f'<style>{css}</style>')
            self.depth_panel = gui.add_folder('Depth')
            with self.depth_panel:
                self.image = gui.add_image(np.zeros((1, 1, 3), dtype=np.uint8), format='png', visible=False)
                self.no_image = gui.add_html('<div class="t2-empty">Waiting for depth</div>')
                self.depth_scale = gui.add_html(
                    '<div class="t2-scale"><span>0.3 m</span><i></i><span>3.0 m</span></div>',
                    visible=False,
                )
            with gui.add_folder('Streams'):
                self.streams = gui.add_html('')
            with gui.add_folder('Robot'):
                self.pose_label = gui.add_html('')
                self.imu = gui.add_html('')
            with gui.add_folder('Joints', expand_by_default=False):
                self.joints = gui.add_html('')
            self.sim_controls = None
            if source == 'sim':
                with gui.add_folder('Simulation', expand_by_default=False):
                    self.harness = gui.add_html('')
                    self.sim_controls = gui.add_button_group('Harness', ('Raise', 'Lower', 'Reset'), visible=False)
                    self.sim_controls.on_click(self._sim_command)
        except BaseException:
            self.server.stop()
            raise
        self.depth_count = 0
        self.has_pose = False
        print(f'WEB_READY: http://{host}:{self.server.get_port()}', flush=True)

    def _sim_command(self, event):
        if not self.sim_controls.visible:
            return
        action = event.target.value.lower()
        try:
            request(SIM_ENDPOINT, {'action': action})
        except (ValueError, RuntimeError, TimeoutError) as error:
            print(f'Simulation {action} failed: {error}', flush=True)
            event.client.add_notification(title='Simulation', body=f'{action.capitalize()} failed.', color='red')

    def publish(self, state, pose, *, update_status):
        if pose is not None:
            self.scene.update(pose)
            self.has_pose = True
        streams = state['streams']
        depth = streams['depth']
        frame = state['depth']['pixels']
        if frame is not None and depth['count'] != self.depth_count:
            self.image.image = depth_preview(frame)
            self.depth_count = depth['count']
            self.image.visible = self.depth_scale.visible = True
            self.no_image.visible = False

        if not update_status:
            return
        self.depth_panel.label = 'Depth · Stale' if depth['status'] == 'stale' else 'Depth'
        rows = []
        for key, name in (('state', 'State'), ('command', 'Command'), ('depth', 'Depth'), ('world', 'World')):
            if key == 'world' and state['source'] != 'sim':
                continue
            stream = streams[key]
            age = stream['age_ms']
            age_text = '—' if age is None else (f'{age / 1000:.1f} s' if age >= 1000 else f'{age:.0f} ms')
            rows.append((name, stream['status'].capitalize(), number(stream['hz']), age_text))
        self.streams.content = table(('Stream', 'Status', 'Hz', 'Age'), rows)

        robot = state['robot']
        if streams['state']['status'] == 'live':
            pose_status = 'Live'
        else:
            pose_status = 'Last received' if self.has_pose else 'Model reference'
        self.pose_label.content = f'<div class="t2-pose">Pose <strong>{pose_status}</strong></div>'
        vectors = [('RPY (°)', robot['rpy_deg']), ('Gyro (rad/s)', robot['gyro'])]
        if state['source'] == 'sim':
            vectors.append(('Position (m)', robot['world_position']))
        self.imu.content = table(('IMU / base', 'X', 'Y', 'Z'), [
            (label, *(number(v, 2) for v in (values if values is not None else (None,) * 3)))
            for label, values in vectors
        ])

        joints = state['joints']
        values = []
        for i, name in enumerate(joints['names']):
            label = name.removeprefix('aa_').removesuffix('_joint').replace('left_', 'L ').replace('right_', 'R ')
            values.append((label.replace('_', ' '), *(
                number(joints[key][i]) if joints[key] is not None else '—'
                for key in ('actual', 'target', 'velocity', 'effort')
            )))
        self.joints.content = table(('Joint', 'q (°)', 'Ref (°)', 'rad/s', 'N·m'), values)

        if self.sim_controls is not None:
            harness = (state['world'] or {}).get('harness', {})
            self.harness.content = table(('Height (m)', 'Support (N)'), [
                (number(harness.get('height'), 2), number(harness.get('force_n'), 0)),
            ])
            self.sim_controls.visible = streams['world']['status'] == 'live'

    def close(self):
        self.server.stop()
