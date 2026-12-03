"""Small MJPEG server for the monitor page's video panels.

sender.py and receiver.py add a branch to their pipeline that encodes a few
small JPEG frames per second into an appsink, and serve the newest frame as
http://<host>:<port>/stream.mjpg, which a browser shows in an <img> tag.

The branch is leaky and drops frames, so a slow or absent viewer never holds
up the video that is being streamed.
"""
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gi.repository import Gst


def branch(name, fps=10, width=480):
    """Pipeline fragment that starts after a tee pad (raw video)."""
    return (f'queue leaky=downstream max-size-buffers=2 ! videoconvert ! videoscale ! '
            f'video/x-raw,width={width},pixel-aspect-ratio=1/1 ! videorate drop-only=true ! '
            f'video/x-raw,framerate={fps}/1 ! jpegenc quality=70 ! '
            f'appsink name={name} emit-signals=true max-buffers=1 drop=true sync=false')


class MjpegServer:
    def __init__(self, port, host='0.0.0.0'):
        self.frame = None
        self.cond = threading.Condition()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path.split('?')[0] == '/frame.jpg':
                    with server.cond:
                        jpeg = server.frame
                    if jpeg is None:
                        return self.send_error(503)
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(jpeg)))
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Access-Control-Allow-Origin', '*')
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return
                if self.path.split('?')[0] not in ('/stream.mjpg', '/'):
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                last = None
                try:
                    while True:
                        with server.cond:
                            server.cond.wait_for(lambda: server.frame is not last, timeout=5)
                            jpeg = last = server.frame
                        if jpeg is None:
                            continue
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n'
                                         b'Content-Length: ' + str(len(jpeg)).encode() +
                                         b'\r\n\r\n' + jpeg + b'\r\n')
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def attach(self, pipeline, name):
        pipeline.get_by_name(name).connect('new-sample', self._on_sample)

    def _on_sample(self, sink):
        sample = sink.emit('pull-sample')
        buf = sample.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        if ok:
            jpeg = bytes(info.data)
            buf.unmap(info)
            with self.cond:
                self.frame = jpeg
                self.cond.notify_all()
        return Gst.FlowReturn.OK
