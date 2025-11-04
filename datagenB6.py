"""   YPL, YJW, JLL, 2021.9.8 - 2024.9.3
for PC: 240902
from /home/jinn/openpilot/aJLLold/Model/datagenB6e.py + super_outJLL.py

Input:
  /home/jinn/dataB6/UHD--2018-08-02--08-34-47--32/, --33/, --37/yuv.h5
  /home/jinn/dataB6/UHD--2018-08-02--08-34-47--32/, --33/, --37/outSC.h5
Output:
  Ximgs.shape = (none, 2x6, 128, 256)  (num_channels = 6, 2 yuv images)
  Xin1 = (none, 8)
  Xin2 = (none, 2)
  Xin3 = (none, 512)
  Ytrue0 = outs[ 0 ].shape = (none, 385)
  Ytrue1 = outs[ 1 ].shape = (none, 386)
  Ytrue2 = outs[ 2 ].shape = (none, 386)
  Ytrue3 = outs[ 3 ].shape = (none, 58)
  Ytrue4 = outs[ 4 ].shape = (none, 200)
  Ytrue5 = outs[ 5 ].shape = (none, 200)
  Ytrue6 = outs[ 6 ].shape = (none, 200)
  Ytrue7 = outs[ 7 ].shape = (none, 8)
  Ytrue8 = outs[ 8 ].shape = (none, 4)
  Ytrue9 = outs[ 9 ].shape = (none, 32)
  Ytrue10 = outs[ 10 ].shape = (none, 12)
  Ytrue11 = outs[ 11 ].shape = (none, 512)

Set larger BATCH_SIZE and STEPS if you have more GPUs.
  Epochs (JLL) != EPOCHS (Keras); Steps (JLL) != STEPS (Keras)
  BATCH_SIZE, STEPS, EPOCHS (BSE) = 2, 10, 60 = 1200 Fs (Imgs) = 1 yuv = 1 video

Small Data: 3 videos
  sData 1: train_files = all_yuvs[0:2], valid_files = all_yuvs[2:3]
  sData 2: train_files = all_yuvs[0:3], valid_files = all_yuvs[2:3]
  sData 3: train_files = valid_files = all_yuvs[0:1] = --37/video.hevc

Big Data: 2031 videos
"""
import os
import h5py
import numpy as np
from tensorflow.keras.models import load_model

#BATCH_SIZE, STEPS, STEPSv, EPOCHS = 2, 2, 2, 10  # for small data and debugging
BATCH_SIZE, STEPS, STEPSv, EPOCHS = 2, 20, 10, 60  # Run Time: 00:07:25; for small data and debugging
TrimImgs = 0  # = 512: Trimed imgs < 1200 per yuv.h5; = 0: No trim: Use len(yuvX)=1200

def oSC_Gen(cfile, supercombo):
  oSCfile = cfile.replace('yuv.h5', 'outSC.h5')

  Xin1 = np.zeros((1, 8), dtype='float32')  # DESIRE_LEN = 8
  Xin2 = np.zeros((1, 2), dtype='float32')  # TRAFFIC_CONVENTION_LEN = 2
  Xin3 = np.zeros((1, 512), dtype='float32')  # rnn state
  Xin2[:, 0] = 1.0
  Xin3_temp = Xin3[0]  #--- np.shape(Xin3_temp) = (512,)

  with h5py.File(cfile, "r") as cf5, h5py.File(oSCfile, 'w') as oSCf5:
    cf5X = cf5['X']
    dataN = len(cf5X)
    oSCf5.create_dataset('X', (dataN-1, 2383))

    for i in range(0, dataN-1):
      vsX1 = cf5X[i]
      vsX2 = cf5X[i+1]  #--- vsX2.shape = (6, 128, 256)
      imgs = np.vstack((vsX1, vsX2))[None]  #--- imgs.shape = (1, 12, 128, 256)
      Xin3[0] = Xin3_temp

      inputs = [imgs, Xin1, Xin2, Xin3]
      outs = supercombo.predict(inputs)
      Xin3_temp = outs[11][0]  #--- np.shape(outs[11][0]) = (512,)  np.shape(outs[11]) = (1, 512)
      Ytrue = np.hstack((outs[0], outs[1], outs[2], outs[3], outs[4],outs[5], outs[6], outs[7], outs[8], outs[9], outs[10], outs[11]))
      oSCf5['X'][i] = Ytrue  #--- Ytrue.shape = (1, 2383)
    print("#--- outSC.h5 was generated")

def datagen(camera_files, steps):
  Ximgs  = np.zeros((BATCH_SIZE, 12, 128, 256), dtype='float32')   # Is YUV input img uint8? No. See float8 ysf = convert_float8(ys) in loadyuv.cl
  Xin1   = np.zeros((BATCH_SIZE, 8), dtype='float32')     # DESIRE_LEN = 8
  Xin2   = np.zeros((BATCH_SIZE, 2), dtype='float32')     # TRAFFIC_CONVENTION_LEN = 2
  Xin3   = np.zeros((BATCH_SIZE, 512), dtype='float32')   # rnn state
  Ytrue0 = np.zeros((BATCH_SIZE, 385), dtype='float32')
  Ytrue1 = np.zeros((BATCH_SIZE, 386), dtype='float32')
  Ytrue2 = np.zeros((BATCH_SIZE, 386), dtype='float32')
  Ytrue3 = np.zeros((BATCH_SIZE, 58), dtype='float32')
  Ytrue4 = np.zeros((BATCH_SIZE, 200), dtype='float32')
  Ytrue5 = np.zeros((BATCH_SIZE, 200), dtype='float32')
  Ytrue6 = np.zeros((BATCH_SIZE, 200), dtype='float32')
  Ytrue7 = np.zeros((BATCH_SIZE, 8), dtype='float32')
  Ytrue8 = np.zeros((BATCH_SIZE, 4), dtype='float32')
  Ytrue9 = np.zeros((BATCH_SIZE, 32), dtype='float32')
  Ytrue10 = np.zeros((BATCH_SIZE, 12), dtype='float32')
  Ytrue11 = np.zeros((BATCH_SIZE, 512), dtype='float32')

  Xin2[:, 0] = 1.0   # traffic_convention[0] = 1.0 = left hand drive like in Taiwan

  if len(camera_files) == 0:
    print('#--- Error: camera_files is empty')
    exit()

  for cfile in camera_files:
    if os.path.isfile(cfile):
      print('#--- cfile exists:', cfile)
      oSCfile = cfile.replace('yuv.h5', 'outSC.h5')
      if os.path.isfile(oSCfile):
        print("#--- oSCfile exists:", oSCfile)
      else:
        print("#--- Generating", oSCfile)
        supercombo = load_model('saved_model/supercombo079.keras', compile=False)
        oSC_Gen(cfile, supercombo)
    else:
      print("#--- datagenB6  Error: cfile doesn't exist")

  Epoch = 1
  Xin3_temp = Xin3[0]  #--- np.shape(Xin3_temp) = (512,)

  while True:
    CFile = 1
    Step = 1
    for cfile in camera_files:
      with h5py.File(cfile, "r") as yuv, h5py.File(oSCfile, "r") as oSC:
        yuvX, oSCX = yuv['X'], oSC['X']  #--- yuvX.shape, oSCX.shape = (1200, 6, 128, 256) (1199, 2383)
        yuvX_len = len(yuvX)  # = 1200
        lastIdx = yuvX_len - 2 - BATCH_SIZE  # cannot be the last frame yuvX_len-1

        if lastIdx < 0:
          print("#--- Skip:", cfile, " lastIdx =", lastIdx)
          continue

        t0 = 0  # index of the initial trimed frame (= 0 for no trim)

        if TrimImgs != 0:  # we trim yuvX if big data (a lot of camera_files)
          t0 = np.random.choice(np.arange(yuvX_len - TrimImgs), size=1)[0]
            # randomly choose the initial frame of trimed yuvX
          lastIdx = TrimImgs - 2 - BATCH_SIZE

        for i in range(0, lastIdx, BATCH_SIZE):
          print("#--- Epoch:", Epoch, "/", EPOCHS, " Step:", Step, "/", steps, " CFile:", CFile, "/", len(camera_files))
          bcount = 0
          while bcount < BATCH_SIZE:
            vsX1 = yuvX[bcount+i+t0]
            vsX2 = yuvX[bcount+i+1+t0]  #--- vsX2.shape = (6, 128, 256)
            Ximgs[bcount] = np.vstack((vsX1, vsX2))  #--- Ximgs.shape = (2, 12, 128, 256)
              # Ximgs[bcount].shape = (12, 128, 256), stack two yuv images i and i+1

            outs = oSCX[bcount]
            Xin3[bcount] = Xin3_temp
            Xin3_temp = outs[1871::]

            Ytrue0[bcount] = outs[0:385]
            Ytrue1[bcount] = outs[385:771]
            Ytrue2[bcount] = outs[771:1157]
            Ytrue3[bcount] = outs[1157:1215]
            Ytrue4[bcount] = outs[1215:1415]
            Ytrue5[bcount] = outs[1415:1615]
            Ytrue6[bcount] = outs[1615:1815]
            Ytrue7[bcount] = outs[1815:1823]
            Ytrue8[bcount] = outs[1823:1827]
            Ytrue9[bcount] = outs[1827:1859]
            Ytrue10[bcount] = outs[1859:1871]
            Ytrue11[bcount] = outs[1871::]

            bcount += 1

          yield Ximgs, Xin1, Xin2, Xin3, Ytrue0, Ytrue1, Ytrue2, Ytrue3, Ytrue4, Ytrue5, Ytrue6, Ytrue7, Ytrue8, Ytrue9, Ytrue10, Ytrue11
          Step += 1
      CFile += 1
    Epoch += 1

def datagen_test(batch_size, cfile, oSCfile):
  Ximgs  = np.zeros((batch_size, 12, 128, 256), dtype='float32')
  Xin1   = np.zeros((batch_size, 8), dtype='float32')
  Xin2   = np.zeros((batch_size, 2), dtype='float32')
  Xin3   = np.zeros((batch_size, 512), dtype='float32')
  Ytrue0 = np.zeros((batch_size, 385), dtype='float32')
  Ytrue1 = np.zeros((batch_size, 386), dtype='float32')
  Ytrue2 = np.zeros((batch_size, 386), dtype='float32')
  Ytrue3 = np.zeros((batch_size, 58), dtype='float32')
  Ytrue4 = np.zeros((batch_size, 200), dtype='float32')
  Ytrue5 = np.zeros((batch_size, 200), dtype='float32')
  Ytrue6 = np.zeros((batch_size, 200), dtype='float32')
  Ytrue7 = np.zeros((batch_size, 8), dtype='float32')
  Ytrue8 = np.zeros((batch_size, 4), dtype='float32')
  Ytrue9 = np.zeros((batch_size, 32), dtype='float32')
  Ytrue10 = np.zeros((batch_size, 12), dtype='float32')
  Ytrue11 = np.zeros((batch_size, 512), dtype='float32')
  Xin2[:, 0] = 1.0

  with h5py.File(cfile, "r") as yuv, h5py.File(oSCfile, "r") as oSC:
    yuvX, oSCX = yuv['X'], oSC['X']
    bcount = 0
    while bcount < batch_size:
      vsX1 = yuvX[bcount]
      vsX2 = yuvX[bcount+1]
      Ximgs[bcount] = np.vstack((vsX1, vsX2))
      outs = oSCX[bcount]
      Ytrue0[bcount] = outs[0:385]
      Ytrue1[bcount] = outs[385:771]
      Ytrue2[bcount] = outs[771:1157]
      Ytrue3[bcount] = outs[1157:1215]
      Ytrue4[bcount] = outs[1215:1415]
      Ytrue5[bcount] = outs[1415:1615]
      Ytrue6[bcount] = outs[1615:1815]
      Ytrue7[bcount] = outs[1815:1823]
      Ytrue8[bcount] = outs[1823:1827]
      Ytrue9[bcount] = outs[1827:1859]
      Ytrue10[bcount] = outs[1859:1871]
      Ytrue11[bcount] = outs[1871::]
      bcount += 1
    Xins  = [Ximgs, Xin1, Xin2, Xin3]
    Ytrue = np.hstack((Ytrue0, Ytrue1, Ytrue2, Ytrue3, Ytrue4, Ytrue5, Ytrue6, Ytrue7, Ytrue8, Ytrue9, Ytrue10, Ytrue11))
    return Xins, Ytrue
