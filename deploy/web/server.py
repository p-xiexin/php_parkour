"""Single-port HTTP frontend for snapshots published by the Web backend."""

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.parse import urlsplit
from deploy.sim.control import SIM_ENDPOINT, request

import fast_simplification
import mujoco



class WebServer:
    def __init__(self, model, host, port, source):
        self.latest = b'null'
        self.pose = b'null'
        geometry = []
        for index in range(model.ngeom):
            g = model.geom(index)
            if g.group[0] == 3 or g.rgba[3] == 0:
                continue
            item = dict(body=int(g.bodyid[0]), position=g.pos.tolist(), quaternion=g.quat.tolist(),
                        color=g.rgba.tolist(), size=g.size.tolist())
            kind = g.type[0]
            if kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.mesh(g.dataid[0])
                vertices = model.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0]+mesh.vertnum[0]]
                faces = model.mesh_face[mesh.faceadr[0]:mesh.faceadr[0]+mesh.facenum[0]]
                if len(faces) > 3000:
                    vertices, faces = fast_simplification.simplify(vertices, faces, target_count=3000)
                item.update(type='mesh', vertices=vertices.tolist(), faces=faces.tolist())
            elif kind == mujoco.mjtGeom.mjGEOM_PLANE:
                item['type'] = 'plane'
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                item['type'] = 'box'
            elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                item['type'] = 'sphere'
            else:
                raise NotImplementedError(f'Web geometry {g.name}: {kind}')
            geometry.append(item)
        scene = json.dumps(dict(geometry=geometry, bodies=model.nbody, source=source)).encode()
        root = Path(__file__).parent.resolve()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if source != 'sim' or self.path != '/api/sim':
                    self.send_error(404)
                    return
                # Browser controls are same-origin JSON; never relay robot commands.
                origin = self.headers.get('Origin')
                if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                    self.send_error(403)
                    return
                if self.headers.get('Content-Type') != 'application/json':
                    self.send_error(415)
                    return
                try:
                    size = int(self.headers.get('Content-Length', '0'))
                    if not 0 < size <= 256:
                        raise ValueError('Invalid request size')
                    message = json.loads(self.rfile.read(size))
                    if not isinstance(message, dict) or message.get('action') not in ('raise','lower','reset'):
                        raise ValueError('Unknown simulation command')
                    result = request(SIM_ENDPOINT, message)
                    code = 200
                except (ValueError, RuntimeError, TimeoutError) as error:
                    result, code = {'ok':False, 'error':str(error)}, 400
                content = json.dumps(result).encode()
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self):
                path = urlsplit(self.path).path
                if path == '/api/state':
                    content, mime = owner.latest, 'application/json'
                elif path == '/api/pose':
                    content, mime = owner.pose, 'application/json'
                elif path == '/api/scene':
                    content, mime = scene, 'application/json'
                else:
                    file = (root / ('index.html' if path == '/' else path.lstrip('/'))).resolve()
                    if not file.is_relative_to(root) or not file.is_file() or file.suffix not in ('.html', '.css', '.js'):
                        self.send_error(404)
                        return
                    content = file.read_bytes()
                    mime = mimetypes.guess_type(file.name)[0] or 'application/octet-stream'
                self.send_response(200)
                self.send_header('Content-Type', mime + '; charset=utf-8')
                self.send_header('Content-Length', str(len(content)))
                self.send_header('Cache-Control', 'no-store' if path.startswith('/api/') else 'no-cache')
                self.end_headers()
                self.wfile.write(content)

            def log_message(self, *_):
                pass  # Polling access logs aren't robot diagnostics.

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        print(f'WEB_READY: http://{host}:{port} (direct connection, no forwarding)', flush=True)

    def publish(self, state=None, pose=None):
        if state is not None:
            self.latest = json.dumps(state, separators=(',', ':'), allow_nan=False).encode()
        if pose is not None:
            self.pose = json.dumps(pose, separators=(',', ':'), allow_nan=False).encode()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
