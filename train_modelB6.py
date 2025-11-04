"""   YPL, YJW, YSW, JLL, 2021.9.8 - 2024.9.2
for PC: 240902
from /home/jinn/openpilot/aJLLold/Model/train_modelB6d.py

1. Use the output files (outSC.h5) of supercombo079.keras as ground truth data to train modelB6
2. Tasks: Path Prediction + Lane Detection + Lead Car Detection
   y_true[2383] = (Ytrue0, Ytrue1, Ytrue2, ..., Ytrue10, Ytrue11)
   y_pred[2383] = outs[0] + ... + outs[11] in sim_output.txt
3. Read modelB6.py + sim_output.txt

Input:
  /home/jinn/dataB6/UHD--2018-08-02--08-34-47--32/, --33/, --37/yuv.h5
  /home/jinn/dataB6/UHD--2018-08-02--08-34-47--32/, --33/, --37/outSC.h5
Output:
  /home/jinn/openpilot/aJLL/Model/saved_model/B6.keras, B6BW.hdf5
  /home/jinn/openpilot/aJLL/Model/output/B6Loss.png, B6LossT.txt, B6YCM.png

Train and Validate Model: Run on 3 terminals
  (sconsvenv) jinn@Liu:~/openpilot/aJLL/Model$ python serverB6.py --port 5557
  (sconsvenv) jinn@Liu:~/openpilot/aJLL/Model$ python serverB6.py --port 5558 --validation
  (sconsvenv) jinn@Liu:~/openpilot/aJLL/Model$ python train_modelB6.py --port 5557 --port_val 5558

Test Model Step 1: /output/B6Sim.png
  (sconsvenv) jinn@Liu:~/openpilot/aJLL/Model$ python simulatorB6.py
Test Model Stehdf5p 2: /output/B6Y.png
  (sconsvenv) jinn@Liu:~/openpilot/aJLL/Model$ python train_modelB6.py

Important Hyper-Parameters (tune these for better results):
  BATCH_SIZE, STEPS, EPOCHS, lr_max, lr_min = 6e-4, 1e-4
"""
import os
import time
import datetime
import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow.keras.backend as KB
from tensorflow.keras.callbacks import Callback, ModelCheckpoint, LambdaCallback

from modelB6 import get_model
from serverB6 import client_generator
from datagenB6 import datagen_test, STEPS, STEPSv, EPOCHS

os.environ['CUDA_VISIBLE_DEVICES'] = "0"

def get_data(hwm, host, port, model):
  for tup in client_generator(hwm=hwm, host=host, port=port):
    Ximgs, Xin1, Xin2, Xin3, Ytrue0, Ytrue1, Ytrue2, Ytrue3, Ytrue4, Ytrue5, Ytrue6, Ytrue7, Ytrue8, Ytrue9, Ytrue10, Ytrue11 = tup

    Xins  = [Ximgs, Xin1, Xin2, Xin3]  #  (imgs, traffic_convection, desire, rnn_state)
    Ytrue = np.hstack((Ytrue0, Ytrue1, Ytrue2, Ytrue3, Ytrue4, Ytrue5, Ytrue6, Ytrue7, Ytrue8, Ytrue9, Ytrue10, Ytrue11))
      #--- Xins[0].shape = (16, 12, 128, 256)
      #--- Ytrue.shape = (16, 2383)
      # we need the following two lines, otherwise we always get #--- y_true.shape[0] = None
    p = model.predict(x=Xins)
    loss1 = custom_loss(Ytrue, p)
    yield Xins, Ytrue

def custom_loss(y_true, y_pred):
    #--- y_true.shape = (None, None)
    #--- y_pred.shape = (None, 2383)
    #--- y_true.shape = (16, 2383)
    #--- y_pred.shape = (16, 2383)
  #loss = tf.keras.losses.mse(y_true, y_pred)  # sMC7a
  #loss = KB.max(KB.abs(y_pred - y_true), axis=-1)  # sMC7b
  #mse_path = tf.keras.losses.mse(y_true[:, 0:384], y_pred[:, 0:384])
  #mse_left_lane = tf.keras.losses.mse(y_true[:, 385:769], y_pred[:, 385:769])
  #mse_right_lane = tf.keras.losses.mse(y_true[:, 770:1154], y_pred[:, 770:1154])
  #loss = 0.4 * mse_path + 0.3 * mse_left_lane + 0.3 * mse_right_lane
  #return loss
  mse1 = tf.keras.losses.mse(y_pred[:, 0:384],    y_true[:, 0:384])     # path
  mse2 = tf.keras.losses.mse(y_pred[:, 385:769],  y_true[:, 385:769])   # ll
  mse3 = tf.keras.losses.mse(y_pred[:, 771:1155], y_true[:, 771:1155])  # rl
  mse4 = tf.keras.losses.mse(y_true, y_pred)
  loss = 0.3 * mse1 + 0.3 * mse2 + 0.3 * mse3 + 0.1 * mse4  # MC13
  return loss

def maxae(y_true, y_pred):
  return KB.max(KB.abs(y_pred - y_true), axis=-1)

class PrintLearningRate(Callback):
  def on_epoch_begin(self, epoch, logs={}):
    lr = KB.eval(self.model.optimizer.lr)
    print('\n', "epoch:", epoch, ', LR: {:.3g}'.format(lr))

def scheduler(epoch):
  return KB.get_value(model.optimizer.lr)

def lr_CosineAnnealing(global_epoch, CA_period, lr_max=1e-4, lr_min=1e-5):
  geMod = global_epoch % CA_period
  warmup = 0
  if global_epoch < warmup:
    lr = lr_max * (global_epoch / warmup)  # linear warmup from 0 to lr_max
  else:
    lr = lr_min + 0.5 * (lr_max - lr_min) * ( 1 + np.cos( np.pi * float(geMod / CA_period) ) )
  return lr

class CosineAnnealing(Callback):
  def __init__(self, CA_period=1, lr_max=5e-4, lr_min=5e-7):
    super().__init__()
    self.CA_period = CA_period
    self.lr_max = lr_max
    self.lr_min = lr_min
    self.global_epoch = 0
    self.lrs = []

  def on_epoch_begin(self, epoch, logs=None):
    self.global_epoch = KB.get_value(epoch)

  def on_batch_begin(self, batch, logs=None):
    lr = lr_CosineAnnealing(global_epoch=self.global_epoch, CA_period=self.CA_period,
                            lr_max=self.lr_max, lr_min=self.lr_min)
    #print("#--- self.global_epoch =", self.global_epoch)
    KB.set_value(self.model.optimizer.lr, lr)

  def on_batch_end(self, batch, logs=None):
    lr = model.optimizer.lr.numpy()
    self.lrs.append(lr)

if __name__=="__main__":
  start = time.time()
  AP = argparse.ArgumentParser(description='Training modelB6')
  AP.add_argument('--host', type=str, default="localhost", help='Data server ip address.')
  AP.add_argument('--port', type=int, default=5557, help='Port of server.')
  AP.add_argument('--port_val', type=int, default=5558, help='Port of server for validation dataset.')
  args = AP.parse_args()

  # Build and Compile model
  model = get_model()
  #model.summary()

  file = "./saved_model/B6BW.hdf5"  # BW: Best Weights
  checkpoint = ModelCheckpoint(file, monitor='loss', verbose=1, save_best_only=True, mode='min')

  lr_max, lr_min =   1e-3,   5e-4
  #lr_max, lr_min = 7.5e-4, 2.5e-4
  #lr_max, lr_min =   5e-4,   1e-4
  CA_period = EPOCHS/1  # EPOCHS/NP = Number of Periods
  lr_schedule = CosineAnnealing(CA_period=CA_period, lr_max=lr_max, lr_min=lr_min)
  printlr = PrintLearningRate()
  updatelr = tf.keras.callbacks.LearningRateScheduler(scheduler)

  txt_log = open('./output/B6LossT.txt', mode='a', buffering=1)
  log = f'----- MC ----- \n{datetime.datetime.now()}'
  txt_log.write(log + '\n' + '\n')
  print('epoch: lr, loss, vloss, max, vmax', file=txt_log)

  def writelog(epoch, logs):
    if epoch % 10 == 0 or epoch == EPOCHS - 1:
      txt_log.write(
        str(epoch+1) + ': ' + str("%0.6f" %logs['lr']) + ', ' \
          + str("%0.4f" %logs['loss']) + ', '  + str("%0.4f" %logs['val_loss']) + ', ' \
          + str("%0.4f" %logs['maxae']) + ', ' + str("%0.4f" %logs['val_maxae']) + '\n' )

  logs_to_txt = LambdaCallback(
    on_epoch_end = writelog,
    on_train_end = lambda logs: txt_log.close()
  )

  callbacks_list = [checkpoint, printlr, updatelr, lr_schedule, logs_to_txt]

  #optimizer = tf.keras.optimizers.AdamW(learning_rate=0.0, weight_decay=0.004, clipvalue=1.0)
  optimizer = tf.keras.optimizers.Adam(learning_rate=lr_max)

  model.compile(optimizer=optimizer, loss=custom_loss, metrics=[maxae])

  ''' 1. Train and validate model '''
  '''
  #model.load_weights('./saved_model/B6BW.hdf5')  # for retraining

  history = model.fit(
            get_data(20, args.host, port=args.port, model=model),
            steps_per_epoch=STEPS, epochs=EPOCHS, verbose=1, callbacks=callbacks_list,
            validation_data=get_data(20, args.host, port=args.port_val, model=model),
            validation_steps=STEPSv)

  model.save('./saved_model/B6.keras')  # rename and save "long" trained .keras

  end = time.time()
  hours, rem = divmod(end-start, 3600)
  minutes, seconds = divmod(rem, 60)
  print("Training Time: {:0>2}:{:0>2}:{:05.2f}".format(int(hours), int(minutes), seconds))
  print("Minimum loss, val_loss, maxae, val_maxae: %.4f  %.4f  %.4f  %.4f" \
    % (min(history.history["loss"]), min(history.history["val_loss"]), \
    min(history.history["maxae"]), min(history.history["val_maxae"])))

  # Plot training results
  LR = history.history["lr"]
  LossT = history.history["loss"]
  LossV = history.history["val_loss"]
  MaxaeV = history.history["val_maxae"]
  with open("./output/B6LossT.txt", "a") as f:
    print("Training Time: {:0>2}:{:0>2}:{:05.2f}".format(int(hours), int(minutes), seconds), file=f)
    print("Minimum loss, val_loss, maxae, val_maxae: %.4f  %.4f  %.4f  %.4f" \
      % (min(history.history["loss"]), min(history.history["val_loss"]), \
      min(history.history["maxae"]), min(history.history["val_maxae"])), file=f)
    log = f'{datetime.datetime.now()}'
    f.write(log + '\n' + '\n')

  plt.subplot(311)
  plt.plot(history.history["loss"])
  plt.plot(history.history["val_loss"])
  plt.ylabel("loss")
  plt.legend(['train', 'validate'], loc='upper right')

  plt.subplot(312)
  plt.plot(history.history["maxae"])
  plt.plot(history.history["val_maxae"])
  plt.ylabel("maxae")
  plt.xlabel("epoch")
  plt.legend(['train', 'validate'], loc='upper right')

  plt.subplot(313)
  plt.plot(history.history["lr"])  # = lr (from Terminal) = lr_schedule (decayed)
  plt.ylabel("learning rate")

  plt.draw()
  plt.savefig('./output/B6Loss.png')
  plt.pause(0.5)
  input("Press ENTER to close ...")
  plt.close()
  '''
  '''2. Test model'''
  
  # Run: (sconsvenv) jinn@Liu:~/openpilot/aJLL/Model$ python train_modelB6.py
  print("#--- Testing ...")

  model.load_weights('./saved_model/B6.keras')  # Load pre-trained model for predicting
  #model.load_weights('./saved_model/B6s.keras')  # B6s from Server A

  cfile = '/home/samwu0217/dataB6/UHD--2018-08-02--08-34-47--37/yuv.h5'
  oSCfile = '/home/samwu0217/dataB6/UHD--2018-08-02--08-34-47--37/outSC.h5'
  Xins, Ytrue = datagen_test(1, cfile, oSCfile)  # Test model on 1 image
  Ypred = model.predict(x=Xins)
    #print("#--- Ypred =", Ypred)

  plt.subplot(211)
  Ytrue_1 = Ytrue[0]  # 1st image
  Ypred_1 = Ypred[0]
  plt.plot(Ytrue_1)
  plt.plot(Ypred_1)
  plt.legend(['Ytrue', 'Ypred'], loc='upper left')
  plt.title('Y-2383', fontweight='bold')  # change to MCx for Md Case x

  plt.subplot(212)
  Ytrue_2 = Ytrue[0][0:385]  # 1st 385 components of 2383-vector
  Ypred_2 = Ypred[0][0:385]
  plt.plot(Ytrue_2)
  plt.plot(Ypred_2)
  plt.legend(['Ytrue', 'Ypred'], loc='upper left')
  plt.title('Y-385', fontweight='bold')

  plt.draw()
  plt.savefig('./output/B6YMC.png')  # save to B6YMCx
  plt.pause(0.5)
  input("Press ENTER to close ...")
  plt.close() 
  