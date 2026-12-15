import time
from mvf.rgb_camera import RGBCamera, CameraConfig

configs = [
    CameraConfig('C1', 0, 'environment', 'fixed', request={'width': 640, 'height': 480, 'fps': 15.0, 'fourcc': 'MJPG'}),
    CameraConfig('C2', 1, 'environment', 'fixed', request={'width': 640, 'height': 480, 'fps': 15.0, 'fourcc': 'MJPG'}),
    CameraConfig('C3', 2, 'environment', 'fixed', request={'width': 640, 'height': 480, 'fps': 15.0, 'fourcc': 'MJPG'}),
    CameraConfig('C4', 3, 'environment', 'fixed', request={'width': 640, 'height': 480, 'fps': 15.0, 'fourcc': 'MJPG'}),
]

cams = []
for c in configs:
    cam = RGBCamera(c)
    opened = cam.open()
    started = cam.start() if opened else False
    info = cam.actual_info()
    print(f"{c.camera_id} (idx {c.index}): opened={opened}, started={started}, err={info.get('last_error')}, backend={info.get('backend')}")
    if started:
        cams.append(cam)
    else:
        cam.close()

time.sleep(1.0)
for cam in cams:
    f = cam.latest()
    has_f = f is not None and f.get('bgr') is not None
    shape = f.get('bgr').shape if has_f else None
    print(f"{cam.config.camera_id}: latest_frame={has_f}, shape={shape}")
    cam.close()
