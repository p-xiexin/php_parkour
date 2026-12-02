"""Rich display only; reads immutable snapshots on its own 5 Hz refresh thread."""

from collections import deque
from contextlib import contextmanager
import os
import sys
import time

from loguru import logger
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from deploy.inference.inputs import Request, button_label

HINTS = {
    '待接管': '已锁定 · {TOGGLE_CONTROL}接管',
    '阻尼': '阻尼 · {STAND} 进入站姿',
    '站姿过渡': '站姿过渡中 · {DAMPING} 阻尼',
    '官方阻尼': '{STAND} 接回 Custom 并进入站姿',
    '站姿保持': '站姿就绪 · {POLICY} 启动 Policy · {DAMPING} 阻尼',
    'Policy 运行': '摇杆移动 · {STAND} 返回站姿 · {DAMPING} 阻尼',
    '官方 Walk': '左杆移动 · 右杆转向 · {DAMPING} 阻尼',
}


def panel(status):
    state = status.get('state', '启动准备')
    if status.get('pending_mode'):
        state = '等待模式确认'
    missing = status.get('missing', ['模型和设备'])
    color = 'green' if state in ('待接管', '站姿保持', 'Policy 运行') and not missing else 'yellow'
    rates = status.get('rates', [0.]*4)
    velocity = status.get('velocity', (0., 0., 0.)) if state in ('Policy 运行', '官方 Walk') else (0., 0., 0.)
    ms = status.get('inference_ms')
    hz = f'{rates[3]:.1f}' if state == 'Policy 运行' else '—'
    table = Table(box=box.SIMPLE, expand=True, padding=(0, 1))
    for title in ('数据连接', '推理状态', '方向输入（归一化）'):
        table.add_column(title, ratio=1)
    for i, (name, inference, direction) in enumerate(zip(
        ('机器人', '深度', '遥控器'),
        ('运行' if state == 'Policy 运行' else ('就绪' if ms is not None else '等待'),
         f'频率 {hz} Hz', f'耗时 {ms:.2f} ms' if ms is not None else '耗时 — ms'),
        ('前进', '横移', '转向'))):
        table.add_row(Text(f'{name} {rates[i]:.1f} Hz', style='green' if rates[i]>0 else 'yellow'),
                      inference, f'{direction} {velocity[i]:+.2f}')
    if state == '启动准备' or (state == '待接管' and missing):
        hint = '等待：' + ' / '.join(missing) if missing else '正在预热模型'
        if status.get('input_hint'):
            hint += ' · ' + status['input_hint']
    elif state == '等待模式确认':
        hint = f"等待机器人确认 {status['pending_mode']} · {button_label(Request.DAMPING)} 阻尼"
    else:
        hint = HINTS[state].format_map({request.name: button_label(request) for request in Request})
    if state in ('阻尼', '官方阻尼', '站姿过渡', '站姿保持', 'Policy 运行', '官方 Walk'):
        hint += f' · {button_label(Request.TOGGLE_CONTROL)}锁定'
    rows = [Text(f'状态：{state}', style=color), table, Text(hint, style=color)]
    if status.get('buttons'):
        rows.append(Text(status['buttons'], justify='right', style='cyan'))
    body = Group(*rows)
    return Panel(body, title='PHP / T2', subtitle=status.get('ownership', '初始化'), border_style=color, width=88)


class Dashboard:
    def __init__(self):
        self.samples = deque(maxlen=180)
        self.status = {}

    def render(self):
        return panel(self.status)

    def update(self, fsm, policy, io, *, missing=None):
        now = time.monotonic()
        counts = (io.interface.receive_count, io.depth.receive_count, io.inputs.receive_count, policy.inference_count)
        self.samples.append((now, counts))
        while len(self.samples) > 2 and self.samples[1][0] < now - 1:
            self.samples.popleft()
        start, previous = self.samples[0]
        rates = [(a - b) / (now - start) if now > start else 0. for a, b in zip(counts, previous)]
        pending = io.pending_mode
        status = dict(missing=missing or [], rates=rates,
                      pending_mode=pending.name if pending is not None else None,
                      input_hint=io.inputs.hint, buttons=io.inputs.button_status,
                      inference_ms=policy.inference_ms, ownership=io.ownership.label)
        if fsm is not None:
            status.update(state=fsm.mode.value, missing=fsm.missing, velocity=fsm.velocity)
        self.status = status


@contextmanager
def open_dashboard(log_file):
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.dup(1), 'w', buffering=1) as terminal, log_file.open('a', buffering=1) as log:
        console = Console(file=terminal)
        dashboard = Dashboard()
        stdout_fd, stderr_fd = os.dup(1), os.dup(2)
        try:
            logger.remove()
            logger.add(log, enqueue=True, backtrace=True, diagnose=False)
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            with Live(console=console, get_renderable=dashboard.render, transient=True,
                      refresh_per_second=5, redirect_stdout=False, redirect_stderr=False):
                yield dashboard
            console.print('推理已退出')
        except Exception as error:
            logger.exception('Inference terminated')
            console.print(f'异常退出：{error}\n完整堆栈：{log_file}', style='red', markup=False)
            raise SystemExit(1) from None
        finally:
            logger.complete()
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(stdout_fd, 1)
            os.dup2(stderr_fd, 2)
            os.close(stdout_fd)
            os.close(stderr_fd)
