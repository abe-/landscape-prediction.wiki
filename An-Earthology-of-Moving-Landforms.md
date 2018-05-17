# An Earthology of Moving Landforms

![](https://github.com/abe-/landscape-prediction/blob/master/gifs/meanders-orig-pred-opt.gif)

Notes pad: https://etherpad.servus.at/p/moving-landforms

This presentation: https://github.com/abe-/landscape-prediction/wiki/An-Earthology-of-Moving-Landforms



![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# Landscape Prediction

**Time dimension in satellite imagery**

- how the temporal dimension affects to the operative nature of aerial imagery 

- Ref: [Conditions of Visuality Under the Anthropocene and Images of the Anthropocene to Come](https://www.e-flux.com/journal/63/60882/conditions-of-visuality-under-the-anthropocene-and-images-of-the-anthropocene-to-come/) Irmgard Emmelhainz

**Machine Learning in computer vision**

- how machines see / produce vision in the context of ML

- Ref: [Ways of Machine Seeing: An introduction](http://www.aprja.net/ways-of-machine-seeing-an-introduction/), Geoff Cox




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)



# Video Prediction - Next Frame Prediction

- Given a set of frames (10 frames) -> what is the next frame?

- Two main approaches:

  - ConvLSTM, Convolutional Long Short Term Memory Network

  - GAN, Generative Adversarial Networks 




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# PredNet

"Deep Predictive Coding Networks for Video Prediction and Unsupervised Learning" 

Bill Lotter, Gabriel Kreiman, and David Cox (2016) -> [Github](https://coxlab.github.io/prednet/)

![](https://coxlab.github.io/prednet/plots/caltech_montage_extrap_1.gif)





![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# LandPreds: A wrapper on top of these video-prediction networks

- It eases the creation of predictions

- Tools for augmenting and randominsing data

- Scrapers to download data from GEE Timelapse

- Viewers and Generators

<img src="https://github.com/abe-/landscape-prediction/raw/master/gifs/diffusion-64.gif" width="600px">




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# [LandPreds] Installation

### 1. Get the platform

This is a project that relies on python2.7, pip, virtualenv and git:

#### python 2.7 + pip + virtualenv

Linuxes and MacOSX have python 2.7 as preinstalled language. You only need to get pip and virtual env. In case of Debian/Ubuntu, this is achived with:
```
sudo apt-get install python-pip
sudo pip install virtualenv
```
In case of MacOSX:
```
sudo easy_install pip
sudo pip install virtualenv
```

In case of Windows, a good guide to install this platform [can be reached here](http://timmyreilly.azurewebsites.net/python-pip-virtualenv-installation-on-windows/).


#### git as code and documentation repository

[here's a quick installation guide for Linux/Mac/Win](https://www.atlassian.com/git/tutorials/install-git#linux)


### 2. Clone the project and create its virtual environment

To retrieve the updated version of this project you need to clone this repository:
```
git clone https://github.com/abe-/landscape-prediction.git
```
Enter then in its folder and create a python environment for it:
```
cd landscape-prediction
virtualenv -p /usr/bin/python2.7 env
source env/bin/activate
```





![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)





# How to use this tool

### 1. Initialize a project

The basic entity of this Landscape Prediction platform is the landpred project. A landpred project is a structure of files and folders aimed to ease the creation of landscape predictions. It encapsulates both the datasets and the neural network within a single directory so that it can be easily transfered to remote training computers and obtain back their results.

To create a landpred the only you need to give a name. Then, inslde the project's main folder, you run:
```
python create_landpred.py LANDPREDNAME
```
Each landpred is a directory initially stored inside the folder "LandPreds". It contains all the necessary files to be trained on a properly configured machine. They are placed dierctly inside this main directory. Additionally, each landpred contains three folders:
```
Data/
Models/
Exports/
```
where the datasets, the obtained models and the prediction results will be stored, respectively.





![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# Steps in ML:

1. [COLLECTING] First, we need to obtain and prepare datasets

2. [PREPROCESS] Then, the data is processed into a suitable format for the NN to wok

3. [TRAINING] Now the model can be trained

4. [FINETUNING] A second training to produce longer predictions

5. [EVALUATION] Tests to visually check the predictions

6. [PREDICT] Now we have a model that is able to produce predictions from incoming sequences of images

[f1, f2, f3,..., f10.png] **-> [ MODEL ] ->** [ f11, f12, f13, ....]



![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)





# Let's populate the project with sample data:

The folder **sample-data** contains a dataset of images of a procedurally animated animation. The source code of the generator, written in Processing, is available in the **generators** folder.

To train a model with this data, we need to copy these 3 directories (Train, Test, Val) to the Data directory of your landpred. For instance, if the project is named "sample" and we are inside its main folder, we would run:
```
cd LandPreds/sample
cp -r ../../sample-data/* Data/
```



![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# The settings.py file

Now we might adjust some settings of the training process. This can be done by editing the settings.py file. 

This file stores the WIDTH and HEIGHT parameters of the predicted images. In order not to overload the memory of the computer, we are forced to used small sizes (128x128, 64x64, 170x128...)

Other hyperparameters of the model can be configured here:
NT=10         // Number of frames to take into account before prediction
EXTRAP=5      // Predicted frames in the finetuning process
NB_EPOCH=100  // Number of times the NN goes through a set of samples
SAMPLES_PER_EPOCH=125  // Samples per epoch
N_SEQ_VAL=32           // Number of validating sequences
BATCH_SIZE=4           // Number of samples the NN analyses in parallel
LR=0.002               // Learning rate

Let's setup with NB_EPOCH=10, SAMPLES_PER_EPOCH=10 and N_SEQ_VAL=2

Now we need to prepare the data to be analyzed by the neural network. To do this, we run the command:
```
python process_data.py
```
It will transform the images into matrices of numbers that will be conveniently store insided the Data folder as well.




![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)




# Google Earth Engine - Timelapse

[https://earthengine.google.com/timelapse](https://earthengine.google.com/timelapse)

![](https://mothership.sg/wp-content/uploads/2016/11/google-earth-timelapse-singapore.jpg)





![](https://github.com/abe-/landscape-prediction/blob/master/gifs/bk.gif)





## 

