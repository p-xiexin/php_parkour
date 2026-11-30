"""Rich display only; reads immutable snapshots on its own 5 Hz refresh thread."""

from rich import box
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

HINTS = {
    '待接管': '已锁定 · 长按 L2+R2 1 秒接管', '接管中': '正在接管…',
    '阻尼': '阻尼 · △ 进入站姿', '站姿过渡': '站姿过渡中 · ○ 阻尼',
    '站姿保持': '站姿就绪 · × 启动 Policy · ○ 阻尼',
    'Policy 运行': '摇杆移动 · △ 返回站姿 · ○ 阻尼', '退出中': '正在退出…',
}


def panel(status):
    state = status.get('state', '只读准备')
    color = 'red' if state == '异常' else ('green' if state in ('待接管', '站姿保持', 'Policy 运行') else 'yellow')
    rates = status.get('rates', [0.]*4)
    velocity = status.get('velocity', (0., 0., 0.)) if state == 'Policy 运行' else (0., 0., 0.)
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
    if state == '只读准备':
        hint = '等待：' + ' / '.join(status.get('missing', ['机器人', '深度', '遥控器', '推理']))
        if status.get('input_hint'):
            hint += ' · ' + status['input_hint']
    elif state == '异常':
        hint = '异常：' + status.get('error', '')
    else:
        hint = HINTS[state]
    if state in ('阻尼', '站姿过渡', '站姿保持', 'Policy 运行', '异常'):
        hint += ' · 长按 L2+R2 1 秒锁定'
    rows = [Text(f'状态：{state}', style=color), table, Text(hint, style=color)]
    if status.get('buttons'):
        rows.append(Text(status['buttons'], justify='right', style='cyan'))
    body = Group(*rows)
    return Panel(body, title='PHP / T2', subtitle=status.get('ownership', '初始化'), border_style=color, width=88)
