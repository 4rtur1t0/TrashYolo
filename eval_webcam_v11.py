import threading
import cv2
from ultralytics import YOLO


class LatestFrameReader:
    """Reads frames in a background thread and keeps only the newest one."""

    def __init__(self, cap):
        self.cap = cap
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # not honored by every backend
        self.lock = threading.Lock()
        self.frame, self.frame_id = None, -1
        #self.running = True
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    @property
    def running(self):
        return self.thread.is_alive() and not self.stop_event.is_set()

    def _loop(self):
        while not self.stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok:
                continue
            with self.lock:
                self.frame, self.frame_id = frame, self.frame_id + 1

    def read(self):
        with self.lock:
            return self.frame_id, (None if self.frame is None else self.frame.copy())

    def release(self):
        self.stop_event.set()
        self.thread.join(timeout=2)
        self.cap.release()


def open_device():
    device = input('Select device (0: own webcam, 1: external webcam, 2: infrared external webcam): ')
    # Inicializar webcam (0 = cámara por defecto)
    if device == '0':
        cap = cv2.VideoCapture(0)
    elif device == '1':
        cap = cv2.VideoCapture("/dev/video4")
    else:
        cap = cv2.VideoCapture("/dev/video2")
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la webcam")
    return cap



if __name__ == '__main__':
    #--------------------------------
    # Select the model
    # Se pueden utilizar redes con más o menos parámetros --> mejores o peores resultados
    # a costa de mayor coste de computación
    #--------------------------------
    BASE = 'yolo11'
    sizes = ['n', 's', 'm', 'l', 'x']
    sizes_name = ['tiny', 'small', 'medium', 'large', 'extra large']
    suffixes = ['', '-seg', '-cls', '-pose', '-obb']
    applications = ['DETECCIÓN (COCO 80 clases)',
                    'SEGMENTACIÓN (COCO 80 CLASES)',
                    'CLASIFICACIÓN (IMAGENET 1000 clases)',
                    'DETECCIÓN DE POSE DE PERSONAS (COCO)',
                    'ORIENTED BOUND BOXES DOTAV1']
    print(50 * '#')
    for i in range(len(applications)):
        print(i, 'APPLICATION: ', applications[i])
    print(50*'#')
    for j in range(len(sizes)):
        print(j, 'SIZE: ', sizes_name[j])
    print(50*'#')

    i = int(input('Select an application: '))
    j = int(input('Select size: '))

    net = BASE + sizes[j] + suffixes[i] + '.pt'
    print('MODEL NAME: ', net)
    #model = YOLO("yolo11x.pt")
    model = YOLO(net)

    cap = open_device()
    reader = LatestFrameReader(cap)  # webcam index or RTSP URL
    last_id = -1

    display_size = (1200, 1200)
    while reader.running:
        fid, frame = reader.read()
        if frame is None or fid == last_id:  # no new frame yet
            cv2.waitKey(1)
            continue
        last_id = fid
        annotated = model(frame, verbose=False, conf=0.3)[0].plot()
        annotated = cv2.resize(annotated, display_size)
        # Mostrar resultado
        try:
            cv2.imshow('YOLO + OpenCV', annotated)
        except:
            pass
        if cv2.waitKey(1) == 27:  # ESC
            break

    reader.release()
    cv2.destroyAllWindows()

    # display_size = (1200, 1200)
    # while True:
    #     ret, frame = cap.read()
    #     if not ret:
    #         break
    #     # Ejecutar YOLO sobre el frame (BGR de OpenCV es aceptado)
    #     results = model(frame, conf=0.3, verbose=True)
    #     # Dibujar las detecciones en la imagen
    #     annotated_frame = results[0].plot()
    #     annotated_frame = cv2.resize(annotated_frame, display_size)
    #     # Mostrar resultado
    #     cv2.imshow('YOLO + OpenCV', annotated_frame)
    #
    #     # Salir     con la tecla 'q'
    #     if cv2.waitKey(1) & 0xFF == ord('q'):
    #         break
    #
    # cap.release()
    # cv2.destroyAllWindows()



