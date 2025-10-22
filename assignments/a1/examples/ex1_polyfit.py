# -*- coding: utf-8 -*-
"""
Created on Thu Jan 14 16:58:08 2016

@author: tm
"""

import numpy as np
import matplotlib.pyplot as pl


def GenRefSet1(N):
  x = np.zeros((2,N))  
  x[0,:] = np.linspace(0,1, N)
  x[1,:] = np.sin(2 * np.pi * x[0,:])
  return x

def GenDataSet1(N, sd_noise=0.1, rand_pred=True):
  x = np.zeros((2,N)) 
  if rand_pred:
      x[0,:] = np.random.rand(N)
  else:
      x[0,:] = np.linspace(0,1,N)
  x[1,:] = np.sin(2 * np.pi * x[0,:]) + np.random.normal(0,sd_noise,N)
  return x
  


    
def EvalPolyBase(degree, x):
    p = degree    
    Xret = np.ones((p, x.size))

    for i in np.arange(1,p):
        tmp = Xret[i-1, :] * x
        Xret[i,:] = tmp           
        
    return Xret

#test section
#p = 4
##xtr = np.arange(0, 2*np.pi, 0.1)
#xtr = np.arange(0, 1, 0.01)
#basCentres = np.linspace(0, 1,p-1)
#basStd = 0.3
#
#
#XtrGauss = EvalGaussBase(basCentres, basStd, xtr)
#XtrPoly = EvalPolyBase(p, xtr)

Ntr = 10
NGT = 100
sd_noise=0.3
rand_pred=False

pl.close('all') 
pl.figure()
 
dGT = GenRefSet1(NGT)
xGT = dGT[0,:]
yGT = dGT[1,:]
XGT = EvalPolyBase(Ntr, xGT)

deg = 4

ax = pl.subplot(111)
ax.set_ylim([-1.5, 1.5])
  

ax.plot(xGT, yGT, ':',  label="ground truth", color='g')                

dtr = GenDataSet1(Ntr, sd_noise=sd_noise, rand_pred=rand_pred)
xtr = dtr[0,:]
ytr = dtr[1,:]
XTr = EvalPolyBase(Ntr, xtr)    
XTrSub = XTr[:deg,:].T  

#computes polynomial fit
w  = np.linalg.pinv(XTrSub).dot(ytr)            
XGTSub = XGT[:deg,:].T  
tmp =   XGTSub.dot(w) 
ax.plot(xGT, tmp, linewidth=0.4, color='b')
            

    
 
    

