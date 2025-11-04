"""   YJW, JLL, 2022.4.29 - 2024.4.25
for 240418
from /home/jinn/openpilot/aJLLold/Model/super_outJLL1.py

(modelB5) wyshih@jinnliu-WS660T:~/B5/aJLL$ python super_outJLL.py
Input:
  /dataB6/...--32, --33, --37/yuv.h5  (len(all_yuvs) = 3)
  /media/wyshih/.../yuv.h5            (len(all_yuvs) = 187)
Output:
  /dataB6/...--32, --33, --37/outSC.h5
  /media/wyshih/.../outSC.h5

pMC:  PC: datagenB6.py + load_model('../models/supercombo079.keras'
sMC1: SA: datagenB6S.py + outSC.h5
Amazing! Speedup: pMC/sMC1 = 66/2 minutes = 33 with val_maxae 24.486/0.126
"""
import os
import h5py
import numpy as np
from tensorflow.keras.models import load_model

supercombo = load_model('saved_model/supercombo079.keras', compile = False)

Xin1 = np.zeros((1, 8), dtype='float32')  # DESIRE_LEN = 8
Xin2 = np.zeros((1, 2), dtype='float32')  # TRAFFIC_CONVENTION_LEN = 2
Xin3 = np.zeros((1, 512), dtype='float32')  # rnn state
#Xin1[:, 0] = 1.0   Important to put "#" See 240418 Q 4
Xin2[:, 0] = 1.0

def outSC_Gen(cfile):
  oSCfile = cfile.replace('yuv.h5', 'outSC.h5')
  #oSCfile = cfile.replace('yuv.h5', 'outSC_Test1.h5')
  Xin3_temp = Xin3[0]  #--- np.shape(Xin3_temp) = (512,)

  with h5py.File(cfile, "r") as cf5, h5py.File(oSCfile, 'w') as oSCf5:
    cf5X = cf5['X']
    dataN = len(cf5X)
    oSCf5.create_dataset('X', (dataN-1, 2383))
    #oSCf5.create_dataset('X', (1, 2383))  # for 'outSC_Test1.h5'

    #for i in range(1):  # for 'outSC_Test1.h5'
    for i in range(0, dataN-1):
      vsX1 = cf5X[i]
      vsX2 = cf5X[i+1]
      imgs = np.vstack((vsX1, vsX2))[None]  #--- imgs.shape = (1, 12, 128, 256)
      Xin3[0] = Xin3_temp

      inputs = [imgs, Xin1, Xin2, Xin3]
      outs = supercombo.predict(inputs)
      Xin3_temp = outs[11][0]
      Ytrue = np.hstack((outs[0], outs[1], outs[2], outs[3], outs[4],outs[5], outs[6], outs[7], outs[8], outs[9], outs[10], outs[11]))
      oSCf5['X'][i] = Ytrue  #--- Ytrue.shape = (1, 2383)
    print("#--- outSC.h5 was generated")

if __name__=="__main__":
  all_yuvs = ['/home/jinn/dataB6/UHD--2018-08-02--08-34-47--37/yuv.h5',
              '/home/jinn/dataB6/UHD--2018-08-02--08-34-47--33/yuv.h5',
              '/home/jinn/dataB6/UHD--2018-08-02--08-34-47--32/yuv.h5']

  '''all_yuvs = ['/media/wyshih/DATA/SSD2_MyPassport/dataB6/UHD--2018-08-02--08-34-47--37/yuv.h5',
              '/media/wyshih/DATA/SSD2_MyPassport/dataB6/UHD--2018-08-02--08-34-47--33/yuv.h5',
              '/media/wyshih/DATA/SSD2_MyPassport/dataB6/UHD--2018-08-02--08-34-47--32/yuv.h5']'''

  '''path = '/media/wyshih/DATA/SSD2_MyPassport/Chunk_1/'
  all_dirs = os.listdir(path)
  all_yuvs = []
  for i in all_dirs:
    Segments = os.listdir(path+i)
      #---  Segments = ['10', '11', '3', '4', '5', '6', '7', '8', '9'] ...
    for j in Segments:
      cfile = path+i+'/'+j+'/yuv.h5'
      if not os.path.isfile(cfile):
        continue
      all_yuvs.append(cfile)'''
        #--- cfile = /media/wyshih/DATA/SSD2_MyPassport/Chunk_1/b0c9d2329ad1606b_2018-07-27--06-03-57/10/yuv.h5

  i = 0
  for cfile in all_yuvs:
    outSCh5 = cfile.replace('yuv.h5', 'outSC.h5')
    i += 1
    print("#--- Generating Index i =", i)

    outSC_Gen(cfile)

    with h5py.File(cfile, "r") as yuv, h5py.File(outSCh5, "r") as outSC:
      yuvX, outSCX = yuv['X'], outSC['X']
      diff = len(yuvX) - len(outSCX)
      if diff != 1:
        print('#--- Error: diff =', diff, ' for outSCh5 =', outSCh5)
        break
  print("#--- Total No. of yuvs =", len(all_yuvs))
  print("#--- Total No. of outSCs =", i)

  #cfile = '/home/jinn/dataB6/UHD--2018-08-02--08-34-47--37/yuv.h5'
  #outSC_Gen(cfile)  # for outSC_Test1.h5
