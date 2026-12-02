"""Local simulation controls; no robot SDK or network control endpoint."""
import zmq

SIM_ENDPOINT = 'ipc:///tmp/php-t2-control.sock'
SIM_WORLD_ENDPOINT = 'ipc:///tmp/php-t2-world.sock'


def request(endpoint, command):
    socket = zmq.Context.instance().socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.connect(endpoint)
    try:
        socket.send_json(command)
        if not socket.poll(1000):
            raise TimeoutError('控制进程未响应')
        response = socket.recv_json()
        if not response.get('ok'):
            raise RuntimeError(response.get('error', '控制失败'))
        return response
    finally:
        socket.close()


class SimulatorOwnership:
    label = '回环仿真（无原厂控制器）'

    def __init__(self, world_endpoint=SIM_WORLD_ENDPOINT):
        self.reset_count = None
        self.world = zmq.Context.instance().socket(zmq.SUB)
        self.world.setsockopt(zmq.CONFLATE, 1)
        self.world.setsockopt(zmq.SUBSCRIBE, b'')
        self.world.connect(world_endpoint)

    def poll_reset(self):
        if not self.world.poll(0):
            return False
        previous = self.reset_count
        self.reset_count = self.world.recv_json()['reset_count']
        return previous is not None and self.reset_count != previous

    def acquire(self):
        request(SIM_ENDPOINT, {"action": "resume", "reset_count": self.reset_count})

    def release(self):
        request(SIM_ENDPOINT, {"action": "lock"})

    def close(self):
        self.world.close(linger=0)
