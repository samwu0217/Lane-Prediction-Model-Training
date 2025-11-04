"""   YPL, YJW, JLL, 2021.9.8 - 2024.8.29
for PC: 240811
from /home/jinn/openpilot/aJLLold/Model/serverB6b.py
"""
import os
import zmq
import six
import h5py
import numpy
import random
import logging
import argparse
from glob import glob
from numpy.lib.format import header_data_from_array_1_0
from datagenB6 import datagen, BATCH_SIZE, STEPS, STEPSv, TrimImgs

if six.PY3:
  buffer_ = memoryview
else:
  buffer_ = buffer  # noqa

logger = logging.getLogger(__name__)

def send_arrays(socket, arrays, stop=False):
  if arrays:
      # The buffer protocol only works on contiguous arrays
    arrays = [numpy.ascontiguousarray(array) for array in arrays]
  if stop:
    headers = {'stop': True}
    socket.send_json(headers)
  else:
    headers = [header_data_from_array_1_0(array) for array in arrays]
    socket.send_json(headers, zmq.SNDMORE)
    for array in arrays[:-1]:
      socket.send(array, zmq.SNDMORE)
    socket.send(arrays[-1])

def recv_arrays(socket):
  headers = socket.recv_json()
  if 'stop' in headers:
    raise StopIteration

  arrays = []
  for header in headers:
    data = socket.recv()
    buf = buffer_(data)
    array = numpy.frombuffer(buf, dtype=numpy.dtype(header['descr']))
    array.shape = header['shape']
    if header['fortran_order']:
      array.shape = header['shape'][::-1]
      array = array.transpose()
    arrays.append(array)

  return arrays

def client_generator(port=5557, host="localhost", hwm=20):
  context = zmq.Context()
  socket = context.socket(zmq.PULL)
  socket.set_hwm(hwm)
  socket.connect("tcp://{}:{}".format(host, port))
  logger.info('client started')
  while True:
    data = recv_arrays(socket)
    yield tuple(data)

def start_server(data_stream, port=5557, hwm=20):
  logging.basicConfig(level='INFO')
  context = zmq.Context()
  socket = context.socket(zmq.PUSH)
  socket.set_hwm(hwm)
  socket.bind('tcp://*:{}'.format(port))

  it = data_stream
  logger.info('server started')
  while True:
    try:
      data = next(it)
      stop = False
      logger.debug("sending {} arrays".format(len(data)))
    except StopIteration:
      it = data_stream
      data = None
      stop = True
      logger.debug("sending StopIteration")

    send_arrays(socket, data, stop=stop)

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description='Data Server')
  parser.add_argument('--port', dest='port', type=int, default=5557, help='Port of the ZMQ server')
  parser.add_argument('--buffer', dest='buffer', type=int, default=20, help='High-water mark. Increasing this increses buffer and memory usage.')
  parser.add_argument('--validation', dest='validation', action='store_true', default=False, help='Serve validation dataset instead.')
  args, more = parser.parse_known_args()

  ''' Small Data: dataB6 '''
  all_yuvs = glob("/home/*/dataB6/*/yuv.h5")  # + glob("/home/*/dataA/*/fcamera.hevc")

  random.seed(0)  # makes the random numbers predictable
  random.shuffle(all_yuvs)
    #print("#--- all_yuvs =", all_yuvs)
    #--- all_yuvs = ['/home/jinn/dataB6/UHD--2018-08-02--08-34-47--37/yuv.h5',
    #                '/home/jinn/dataB6/UHD--2018-08-02--08-34-47--32/yuv.h5',
    #                '/home/jinn/dataB6/UHD--2018-08-02--08-34-47--33/yuv.h5']

  #train_files = all_yuvs[0:3]
  #valid_files = all_yuvs[2:3]
  train_files = all_yuvs[2:3]  # --37/yuv.h5, MC3, MC5f
  valid_files = all_yuvs[2:3]

  if args.validation:
    camera_files = valid_files
  else:
    camera_files = train_files

  TImgs, TImgsBS = 0, 0
  for cfile in camera_files:
    with h5py.File(cfile, "r") as yuv:
      yuvX = yuv['X']  #--- yuvX.shape = (1200, 6, 128, 256)
      if TrimImgs == 0:
        TImgs = TImgs + len(yuvX)
        TImgsBS = TImgsBS + len(yuvX) - BATCH_SIZE
      else:
        if len(yuvX) < TrimImgs:
          print("#--- Remove:", cfile, " len(yuvX) =", len(yuvX))
          camera_files.remove(cfile)
        else:
          TImgs = TImgs + TrimImgs
          TImgsBS = TImgsBS + TrimImgs - BATCH_SIZE
  steps = TImgsBS // BATCH_SIZE

  if args.validation:
    print("#--- Total Valid Images, BATCH_SIZE, steps/epoch =", TImgs, BATCH_SIZE, steps)
    if STEPSv < steps:
      steps = STEPSv  # set STEPSv = steps in datagenB6 for big data
      print("#--- steps for small data =", steps)
  else:
    print("#--- Total Train Images, BATCH_SIZE, steps/epoch =", TImgs, BATCH_SIZE, steps)
    if STEPS < steps:
      steps = STEPS  # set STEPS = steps in datagenB6 for big data
      print("#--- steps for small data =", steps)

  data_s = datagen(camera_files, steps)
  start_server(data_s, port=args.port, hwm=args.buffer)
