"""Local simulation controls; no robot SDK or network control endpoint."""
import zmq

SIM_ENDPOINT = 'ipc:///tmp/php-t2-control.sock'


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

    def acquire(self):
        request(SIM_ENDPOINT, {"action": "resume"})

    def release(self):
        request(SIM_ENDPOINT, {"action": "lock"})
